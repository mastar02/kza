//! AR226-N. Reconstruct simultaneous intervals *after* the ordinary election.
//! Delays are already in the synthetic mixtures. Another role never gets
//! a shifted interval, another detection attempt or a publication.
use super::{Arm, Cache, Hasher, Plan, SHA256, hex, synthesize};
use crate::{Input, Profile, ROOMS, Trial, WakeArbiter, replay_observed};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::traits::{VadEngine, WakeEngine};
use nexa_proto::v1::AudioUtterance;
use serde_json::{Value, json};
use std::{collections::BTreeSet, io::Write, sync::Arc, time::Duration};

pub(crate) fn validate(plan: &Plan) {
    assert!((1..=192).contains(&plan.samples.len()));
    assert!((1..=1800).contains(&plan.trials.len()));
    let mut ids = BTreeSet::new();
    for s in &plan.samples {
        // Sample::load checks the tune ID, waveform digest and annotations.
        assert!(ids.insert(&s.id));
    }
    // Only the registered lossless subset of array_lab.py.
    for (name, p) in &plan.profiles {
        assert!(matches!(name.as_str(), "clear" | "gain" | "impact" | "tie"));
        validate_profile(name, p);
    }
    for t in &plan.trials {
        assert!(t.sample < plan.samples.len() && t.rotation < ROOMS.len());
        assert!(plan.profiles.contains_key(&t.profile));
        let mut order = t.order;
        order.sort_unstable();
        assert_eq!(order, [0, 1, 2, 3]);
    }
}

fn validate_profile(name: &str, p: &Profile) {
    let tie = name == "tie";
    assert_eq!(p.loss, None);
    assert_eq!(p.hit, (name == "impact").then_some(1));
    assert_eq!(p.shared_noise, tie);
    assert_eq!(p.wake, [5; 4]);
    assert_eq!(p.score, [740; 4]);
    assert_eq!(
        p.signal,
        if tie {
            [1000; 4]
        } else {
            [1000, 470, 270, 150]
        }
    );
    assert_eq!(p.delay, if tie { [0; 4] } else { [0, 1, 2, 1] });
    assert_eq!(
        p.gain,
        if name == "gain" {
            [550, 1950, 1100, 1000]
        } else {
            [1000; 4]
        }
    );
}

fn fingerprint(bytes: &[u8]) -> String {
    let mut hash = Hasher::new(&SHA256);
    hash.update(bytes);
    hex(hash)
}

// A capped endpoint can end in a half frame. Search all sample offsets
// before checking alignment, so an off-grid duplicate cannot be hidden.
fn locate(pcm: &[f32], clip: &[u8]) -> Option<usize> {
    let (words, rest) = clip.as_chunks::<4>();
    let first = *words.first()?;
    if !rest.is_empty() || words.len() > 112_000 || !words.len().is_multiple_of(FRAME_SAMPLES / 2) {
        return None;
    }
    let mut matches = pcm.windows(words.len()).enumerate().filter(|(_, part)| {
        part[0].to_le_bytes() == first
            && part
                .iter()
                .zip(words)
                .all(|(x, bytes)| x.to_le_bytes() == *bytes)
    });
    let (start, _) = matches.next()?;
    (start.is_multiple_of(FRAME_SAMPLES) && matches.next().is_none()).then_some(start)
}

pub(crate) struct Streams {
    by_role: [Arc<[f32]>; 4],
    rotation: usize,
}

impl Streams {
    #[cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
    pub(crate) fn unrotated(inputs: &[Input; 4]) -> Self {
        Self {
            by_role: inputs.each_ref().map(|v| v.pcm.clone()),
            rotation: 0,
        }
    }

    pub(crate) fn annotate(&self, u: &AudioUtterance, event: &mut Value) {
        assert_eq!(u.sample_rate, 16_000);
        assert!(u.parakeet_shadow_text.is_empty() && u.parakeet_latency_ms == 0);
        assert!(u.follow_up_of.is_empty());
        let room = ROOMS.iter().position(|&r| r == u.room_id).unwrap();
        let role = (room + 4 - self.rotation) % 4;
        let start = locate(&self.by_role[role], &u.pcm_f32le)
            .unwrap_or_else(|| panic!("unresolved winner interval"));
        let samples = u.pcm_f32le.len() / 4;
        let peers = self.by_role.each_ref().map(|pcm| {
            let bytes: Vec<_> = pcm[start..start + samples]
                .iter()
                .map(|x| x.to_le_bytes())
                .collect();
            fingerprint(bytes.as_flattened())
        });
        let hash = fingerprint(&u.pcm_f32le);
        assert_eq!(peers[role], hash);
        event["clipped"] = json!(u.leading_speech_cut);
        event["samples"] = json!(samples);
        event["start"] = json!(start);
        event["sha256"] = json!(hash);
        event["peers"] = json!(peers);
    }
}

pub(crate) trait Observer: Sync {
    #[cfg(feature = "voice-lab")]
    fn admission(&self) -> bool {
        false
    }

    fn publication(&self, u: &AudioUtterance, event: &mut Value, detected: u64);
}

impl Observer for Streams {
    fn publication(&self, u: &AudioUtterance, event: &mut Value, _: u64) {
        self.annotate(u, event);
    }
}

async fn emit(
    index: usize,
    t: &Trial,
    p: &Profile,
    inputs: [Input; 4],
    new_arbiter: &impl Fn() -> WakeArbiter,
    observer: &dyn Observer,
    results: &mut impl Write,
) {
    let hashes = inputs
        .each_ref()
        .map(|v| v.feed.as_ref().unwrap().trace.hash.clone());
    let observed = tokio::time::timeout(
        Duration::from_secs(15),
        replay_observed(t, p, inputs, new_arbiter(), |_| {}, Some(observer)),
    )
    .await
    .unwrap();
    let events = observed["publications"].as_array().unwrap();
    for room in ROOMS {
        let count = events.iter().filter(|e| e["room"] == room).count();
        assert_eq!(observed["counts"][room]["published"], count);
    }
    writeln!(
        results,
        "{}",
        json!({"index":index,"hashes":hashes,"observed":observed})
    )
    .unwrap();
}

pub(crate) async fn run(
    plan: &Plan,
    sources: &[Vec<f32>],
    vad: impl VadEngine,
    wake: impl WakeEngine,
    traces: impl Write,
    results: impl Write,
) {
    run_with(
        plan,
        sources,
        (vad, wake),
        traces,
        results,
        std::convert::identity,
        WakeArbiter::default,
    )
    .await;
}

pub(crate) async fn run_with<O: Observer>(
    plan: &Plan,
    sources: &[Vec<f32>],
    (vad, wake): (impl VadEngine, impl WakeEngine),
    traces: impl Write,
    mut results: impl Write,
    wrap: impl Fn(Streams) -> O,
    new_arbiter: impl Fn() -> WakeArbiter,
) {
    let mut cache = Cache::new(vad, wake, None, traces);
    assert_eq!(sources.len(), plan.samples.len());
    for (index, t) in plan.trials.iter().enumerate() {
        let p = &plan.profiles[&t.profile];
        let inputs = [0, 1, 2, 3].map(|role| {
            let mut input =
                synthesize(&plan.samples[t.sample], &sources[t.sample], p, role, t.seed);
            let mut feed = cache.resolve(input.pcm.clone());
            feed.arm = Arm::Primary;
            input.feed = Some(feed);
            input
        });
        let streams = Streams {
            by_role: inputs.each_ref().map(|v| v.pcm.clone()),
            rotation: t.rotation,
        };
        let observer = wrap(streams);
        emit(index, t, p, inputs, &new_arbiter, &observer, &mut results).await;
    }
    cache.flush();
    results.flush().unwrap();
}

#[cfg(test)]
#[path = "alternate/tests.rs"]
mod tests;

#[path = "alternate/reserve.rs"]
pub(crate) mod reserve;

#[cfg(feature = "voice-lab")]
#[path = "alternate/admission.rs"]
pub(crate) mod admission;
