//! HF30-V. Paired endpoint replay, not a real wake or permission experiment.
//! One Silero pass per stimulus. No audio device, recognizer, Brain or action.
#![allow(clippy::unwrap_used)]

mod candidate;
mod sealed;
mod tests;

use super::{EndpointDecision, PostWakeEndpoint};
use crate::command_tail::{CommandTails, FRAMES};
use crate::dsp::{FRAME_SAMPLES as N, NoiseFloorTracker, frame_duration, frame_rms};
use crate::prefix_guard::PrefixGuard;
use crate::traits::VadEngine;
use ring::digest::{Context, SHA256};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use uuid::Uuid;

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    voice_index: usize,
    pair: usize,
    profile: String,
    category: String,
    onset: usize,
    end: usize,
    samples: usize,
}

impl Case {
    // Separate speakers AND scripts. No other speaker from the TV mix.
    fn part(&self) -> Option<&'static str> {
        if self.profile == "overlap" {
            return None;
        }
        match (self.voice_index, self.pair % 4) {
            (0, 1) => Some("design"),
            (1..=3, 0 | 2 | 3) => Some("validation"),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
enum Mix {
    Soft,
    Raised,
    SoftRaised,
}

const MIXES: [Mix; 3] = [Mix::Soft, Mix::Raised, Mix::SoftRaised];
const MARKS: [usize; 2] = [400, 640];

// Preserve the whole preamble through the synthetic trigger. Then apply a
// single gain to the original WAV, adding a cyclic copy of its own pre-roll
// noise. Both envelopes settle over 5 ms. No speech replacement or frame AGC.
fn mix(pcm: &[f32], edge: usize, profile: &str, mix: Mix) -> Vec<f32> {
    let (gain, low, high) = match profile {
        "near" => (0.125, 0.00055, 0.0029),
        "far" => (0.375, 0.0017, 0.0032),
        "pause" => (0.16, 0.00055, 0.0029),
        _ => panic!("unregistered profile"),
    };
    let bed = &pcm[..20 * N];
    assert!(edge >= bed.len() && edge < pcm.len());
    let scale = if mix == Mix::Soft { low } else { high } / frame_rms(bed);
    let gain = if mix == Mix::Raised { 1. } else { gain };
    let mut out = pcm.to_vec();
    for (i, v) in out[edge..].iter_mut().enumerate() {
        let ramp = (i + 1).min(80) as f32 / 80.;
        *v = *v * (1. + (gain - 1.) * ramp) + bed[i % bed.len()] * scale * ramp;
        assert!((-1.0..=1.0).contains(v), "invalid mix");
    }
    out
}

#[derive(Clone, Copy)]
struct Frame {
    rms: f32,
    vad: f32,
}

fn scan(vad: &mut impl VadEngine, pcm: &[f32]) -> (Vec<Frame>, String) {
    assert!(pcm.len().is_multiple_of(N));
    vad.reset();
    let mut hash = Context::new(&SHA256);
    let frames = pcm
        .as_chunks::<N>()
        .0
        .iter()
        .map(|samples| {
            let rms = frame_rms(samples);
            let vad = vad.speech_probability(samples).unwrap();
            assert!(rms > 0. && (0.0..=1.0).contains(&vad));
            hash.update(&rms.to_le_bytes());
            hash.update(&vad.to_le_bytes());
            Frame { rms, vad }
        })
        .collect();
    (frames, sealed::hex(hash.finish().as_ref()))
}

fn quiet(tail: &[Frame]) -> bool {
    // Feed the closing frame too. A voiced pair can straddle the boundary.
    if tail.len() <= usize::from(FRAMES) {
        return false;
    }
    let tails = CommandTails::default();
    let (_stop, rx) = watch::channel(false);
    let monitor = tails.open("synthetic", 0, rx.clone(), rx);
    let id = Uuid::nil();
    monitor.frame(tail[0].vad, tail[0].rms, false);
    monitor.begin(id);
    for f in &tail[1..=usize::from(FRAMES)] {
        monitor.frame(f.vad, f.rms, false);
    }
    monitor.lab_quiet(id)
}

#[derive(Debug, PartialEq, Serialize)]
struct End {
    decision: &'static str,
    stop: usize,
    intact: bool,
    quiet: bool,
}

impl End {
    fn good(&self) -> bool {
        self.decision == "complete" && self.intact && self.quiet
    }
}

#[derive(Serialize)]
struct Row {
    id: String,
    category: String,
    profile: String,
    mark_ms: usize,
    mix: Mix,
    onset: usize,
    end: usize,
    edge: usize,
    trace_sha256: String,
    trigger_rms: f32,
    trigger_vad: f32,
    preroll_voice_frames: usize,
    floor: f32,
    armed: bool,
    longest_vad: usize,
    longest_soft: usize,
    baseline: End,
    candidate: End,
}

fn measure(case: &Case, pcm: &[f32], mark_ms: usize, mode: Mix, vad: &mut impl VadEngine) -> Row {
    assert_eq!(case.samples, pcm.len());
    assert!(
        case.onset < case.end && case.end <= pcm.len(),
        "invalid BA15 span"
    );
    let mark = case
        .onset
        .checked_add(mark_ms.checked_mul(16).unwrap())
        .unwrap();
    let first = mark.div_ceil(N);
    let start = first
        .checked_sub(1 + 15)
        .unwrap_or_else(|| panic!("missing trigger or pre-roll"));
    let edge = first.checked_mul(N).unwrap();
    assert!(
        edge < pcm.len() && start * N <= case.onset,
        "marker outside window"
    );
    let pcm = mix(pcm, edge, &case.profile, mode);
    let (trace, trace_sha256) = scan(vad, &pcm);
    let trigger = trace[first - 1];
    let mut floor = NoiseFloorTracker::default();
    let mut guard = PrefixGuard::default();
    for f in &trace[..first - 1] {
        if f.vad < 0.2 {
            floor.observe(f.rms);
        }
        guard.push(f.vad >= 0.35, f.rms);
    }
    if trigger.vad < 0.2 {
        floor.observe(trigger.rms);
    }
    // The markers are at most 720 ms into the utterance. The ordinary
    // 1.2 s prefix covers the annotation even without any onset extension.
    let preroll_voice_frames = trace[start..first - 1]
        .iter()
        .filter(|f| f.vad >= 0.35)
        .count();
    let floor = floor.floor();
    let available = !guard.clipped_speech(15);
    let replay = |enabled| {
        let base = PostWakeEndpoint::with_preroll_speech(floor, preroll_voice_frames >= 3);
        let mut ep = candidate::Candidate::new(base, enabled, trigger.rms, trigger.vad);
        let armed = available && ep.armed;
        for (i, f) in trace.iter().enumerate().skip(first) {
            let n = N.min(ep.base.remaining().as_millis() as usize * 16);
            let decision = ep.observe(f.rms, Some(f.vad), frame_duration(n), available);
            let label = match decision {
                EndpointDecision::Listening => continue,
                EndpointDecision::Complete => "complete",
                EndpointDecision::IncompleteAtMax => "incomplete",
                EndpointDecision::NoSpeech => "no_speech",
            };
            let stop = i * N + n;
            let result = End {
                decision: label,
                stop,
                intact: available && start * N <= case.onset && stop >= case.end,
                quiet: decision.dispatches() && quiet(&trace[i..]),
            };
            return (result, armed);
        }
        panic!("short BA15 tail");
    };
    let (baseline, _) = replay(false);
    let (candidate, armed) = replay(true);
    // Upper bounds on qualifying full frames. Never feed a diagnostic
    // back into an endpoint, or give credit for a partial terminal frame.
    let longest = |level: bool| {
        trace[first..baseline.stop / N]
            .split(|f| {
                f.vad < candidate::SOFT_VOICE_VAD
                    || (level
                        && !(candidate::SOFT_VOICE_LEVEL..super::VAD_AGC_MIN_PEAK_RMS)
                            .contains(&f.rms))
            })
            .map(<[_]>::len)
            .max()
            .unwrap_or(0)
    };
    Row {
        id: case.id.clone(),
        category: case.category.clone(),
        profile: case.profile.clone(),
        mark_ms,
        mix: mode,
        onset: case.onset,
        end: case.end,
        edge,
        trace_sha256,
        trigger_rms: trigger.rms,
        trigger_vad: trigger.vad,
        preroll_voice_frames,
        floor,
        armed,
        longest_vad: longest(false),
        longest_soft: longest(true),
        baseline,
        candidate,
    }
}

#[derive(Default, Serialize)]
struct Counts {
    total: usize,
    armed: usize,
    six_vad: usize,
    six_joint: usize,
    before_intact_quiet: usize,
    after_intact_quiet: usize,
    changed: usize,
    gains: usize,
    vetoes: usize,
}

impl Counts {
    fn observe(&mut self, row: &Row) {
        self.total += 1;
        self.armed += usize::from(row.armed);
        self.six_vad += usize::from(row.armed && row.longest_vad >= 6);
        self.six_joint += usize::from(row.armed && row.longest_soft >= 6);
        self.before_intact_quiet += usize::from(row.baseline.good());
        self.after_intact_quiet += usize::from(row.candidate.good());
        if row.baseline != row.candidate {
            self.changed += 1;
            if row.category == "request"
                && row.baseline.decision == "incomplete"
                && row.candidate.good()
            {
                self.gains += 1;
            } else {
                self.vetoes += 1;
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "HF30-V requires the sealed BA15 development bank and pinned CPU Silero"]
fn synthetic_ba15() {
    use crate::hw::onnx::{Silero, init_cpu};
    use std::env;
    use std::path::PathBuf;
    let root = PathBuf::from(env::var_os("NEXA_HF30_ROOT").unwrap());
    let part = env::var("NEXA_HF30_PART").unwrap();
    let order = env::var("NEXA_HF30_ORDER").unwrap();
    sealed::run(&root, &part, &order, |path| {
        init_cpu().unwrap();
        Silero::open(path).unwrap()
    });
}
