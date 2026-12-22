//! One causal CPU pass per distinct synthetic mixture, reused across roles,
//! rotations and arrival orders. No model input is derived from outcomes.
use std::collections::BTreeMap;
use std::future::Future;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Wake, Waker};

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::traits::{AudioError, VadEngine, WakeEngine};
use ring::digest::{Context as Hasher, SHA256};
use serde_json::{Value, json};
use tokio::sync::{Notify, oneshot};

use super::{Input, Plan, Trial, replay, synthesize};

#[cfg(feature = "voice-lab")]
#[path = "measured/rank.rs"]
mod rank;

#[cfg(all(feature = "voice-lab", unix))]
#[path = "measured/tempo.rs"]
mod tempo;

#[path = "measured/alternate.rs"]
pub(super) mod alternate;

#[path = "measured/witness.rs"]
pub(super) mod witness;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arm {
    Forced,
    Silero,
    Primary,
    Hypothetical,
}

pub(super) struct Trace {
    hash: String,
    vad: Vec<f32>,
    primary: Vec<f32>,
    probe: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct Feed {
    arm: Arm,
    trace: Arc<Trace>,
    pcm: Arc<[f32]>,
}

// Both callbacks have independent cursors. A cold timeline for each replay
// prevents a skipped or repeated call from hiding in a run of identical PCM.
// Hashing scores offline never advances this live pair of cursors.
#[derive(Clone)]
pub(super) struct Timeline {
    feed: Feed,
    calls: Arc<AtomicUsize>,
}

impl Timeline {
    pub(super) fn new(feed: Feed) -> Self {
        Self {
            feed,
            calls: Arc::default(),
        }
    }

    fn check(&self, index: usize, wake: bool, samples: &[f32]) {
        assert_eq!(
            self.calls.fetch_add(1, Ordering::Relaxed),
            2 * index + usize::from(wake),
            "model call out of phase"
        );
        let start = index * FRAME_SAMPLES;
        let expected = &self.feed.pcm[start..start + FRAME_SAMPLES];
        assert!(
            samples
                .iter()
                .map(|f| f.to_bits())
                .eq(expected.iter().map(|f| f.to_bits())),
            "PCM misalignment"
        );
    }

    pub(super) fn vad(&self, index: usize, samples: &[f32], proxy: f32) -> f32 {
        self.check(index, false, samples);
        match self.feed.arm {
            Arm::Forced => proxy,
            _ => self.feed.trace.vad[index],
        }
    }

    pub(super) fn wake(&self, index: usize, samples: &[f32], forced: f32) -> f32 {
        self.check(index, true, samples);
        self.feed.score(index, forced)
    }

    pub(super) fn finish(&self) {
        assert_eq!(
            self.calls.load(Ordering::Relaxed),
            self.feed.trace.vad.len() * 2,
            "incomplete model calls"
        );
    }
}

impl Feed {
    fn score(&self, index: usize, forced: f32) -> f32 {
        match self.arm {
            Arm::Forced | Arm::Silero => forced,
            Arm::Primary => self.trace.primary[index],
            Arm::Hypothetical => {
                let primary = self.trace.primary[index];
                let probe = self.trace.probe[index];
                // Test-only counterfactual. An ordinary crossing always keeps
                // its exact score even if the local P12 score is higher.
                if primary < 0.40 && probe >= 0.90 {
                    probe
                } else {
                    primary
                }
            }
        }
    }

    // Independent postprocessing reconstructs this exact sequence from both
    // raw heads. It cannot silently swap a physical room with its relative role.
    fn paired_hash(&self) -> String {
        assert!(matches!(self.arm, Arm::Primary | Arm::Hypothetical));
        let mut hash = Hasher::new(&SHA256);
        for (n, vad) in self.trace.vad.iter().enumerate() {
            hash.update(&vad.to_le_bytes());
            hash.update(&self.score(n, 0.0).to_le_bytes());
        }
        hex(hash)
    }
}

pub(super) fn sha(pcm: &[f32]) -> String {
    let mut hash = Hasher::new(&SHA256);
    let mut bytes = [0; FRAME_SAMPLES * 4];
    let (frames, rest) = pcm.as_chunks::<FRAME_SAMPLES>();
    assert!(!frames.is_empty() && rest.is_empty());
    for frame in frames {
        for (chunk, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(frame) {
            *chunk = sample.to_le_bytes();
        }
        hash.update(&bytes);
    }
    hex(hash)
}

fn hex(hash: Hasher) -> String {
    let mut encoded = String::with_capacity(64);
    for x in hash.finish().as_ref() {
        use std::fmt::Write as _;
        write!(encoded, "{x:02x}").unwrap();
    }
    encoded
}

pub(super) struct Cache<V, W, T> {
    vad: V,
    wake: W,
    probe: Option<W>,
    writer: T,
    entries: BTreeMap<String, Arc<Trace>>,
}

impl<V: VadEngine, W: WakeEngine, T: Write> Cache<V, W, T> {
    pub(super) fn new(vad: V, wake: W, probe: Option<W>, writer: T) -> Self {
        Self {
            vad,
            wake,
            probe,
            writer,
            entries: BTreeMap::new(),
        }
    }

    pub(super) fn flush(&mut self) {
        self.writer.flush().unwrap();
    }

    pub(super) fn resolve(&mut self, pcm: Arc<[f32]>) -> Feed {
        let key = sha(&pcm);
        let trace = self.entries.entry(key.clone()).or_insert_with(|| {
            self.vad.reset();
            self.wake.reset();
            if let Some(probe) = self.probe.as_mut() {
                probe.reset();
            }
            let mut trace = Trace {
                hash: key,
                vad: vec![],
                primary: vec![],
                probe: vec![],
            };
            for frame in pcm.as_chunks::<FRAME_SAMPLES>().0 {
                let v = self.vad.speech_probability(frame).unwrap();
                let p = self.wake.wake_score(frame).unwrap();
                assert!((0.0..=1.0).contains(&v) && (0.0..=1.0).contains(&p));
                assert!(self.wake.additional_score().is_none());
                trace.vad.push(v);
                trace.primary.push(p);
                if let Some(probe) = self.probe.as_mut() {
                    let q = probe.wake_score(frame).unwrap();
                    assert!((0.0..=1.0).contains(&q) && probe.additional_score().is_none());
                    trace.probe.push(q);
                }
            }
            let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let mut row = json!({
                "pcm_sha256":trace.hash,"vad":bits(&trace.vad),"primary":bits(&trace.primary),
            });
            if !trace.probe.is_empty() {
                row["probe"] = json!(bits(&trace.probe));
            }
            writeln!(self.writer, "{row}").unwrap();
            Arc::new(trace)
        });
        Feed {
            trace: trace.clone(),
            pcm,
            arm: Arm::Forced,
        }
    }
}

// The original driver lets the last VAD call proceed immediately. On a
// transport loss that can race the last claim. The measured arms hold it,
// enqueue *one* trailing scalar after the final block has been consumed and
// wait for a writable notification. The scalar cannot form a model frame.
// Source and consumer are polled by one room task. We only poll the reserve
// once, when the queue is provably nonempty, then drop it without a write.
pub(super) struct Drained(pub(super) Notify);

impl Wake for Drained {
    fn wake(self: Arc<Self>) {
        self.0.notify_one();
    }
}

pub(super) type Fence = oneshot::Sender<Arc<Drained>>;

pub(super) async fn arm_fence(
    producer: &mut CaptureProducer,
    pcm: &[f32],
    request: oneshot::Receiver<Fence>,
) -> Result<(), AudioError> {
    let notify = request.await.map_err(|_| AudioError::Unavailable)?;
    producer
        .try_push(&[0.0])
        .map_err(|_| AudioError::Unavailable)?;
    let done = Arc::new(Drained(Notify::new()));
    let capacity = producer.capacity();
    let waker = Waker::from(done.clone());
    // The wait has to request the entire ring, even if a future fixture
    // is shorter than its capacity. No filler enters the capture stream.
    let filler = (pcm.len() < capacity).then(|| vec![0.; capacity]);
    let full = &filler.as_deref().unwrap_or(pcm)[..capacity];
    let mut reserve = std::pin::pin!(producer.push(full));
    assert!(
        reserve
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
    notify.send(done).map_err(|_| AudioError::Unavailable)
}

pub(super) async fn paired(inputs: &[Input; 4], trial: &Trial, p: &super::Profile) -> Value {
    let mut arms = serde_json::Map::new();
    let hashes = inputs
        .each_ref()
        .map(|v| &v.feed.as_ref().unwrap().trace.hash);
    let hypothetical = !inputs[0].feed.as_ref().unwrap().trace.probe.is_empty();
    let conditions = if hypothetical {
        [
            ("primary", Arm::Primary),
            ("desk_p12", Arm::Hypothetical),
            ("all_p12", Arm::Hypothetical),
        ]
    } else {
        [
            ("forced", Arm::Forced),
            ("silero", Arm::Silero),
            ("primary", Arm::Primary),
        ]
    };
    for (name, arm) in conditions {
        let mut views = inputs.clone();
        for (role, v) in views.iter_mut().enumerate() {
            let room = super::ROOMS[(trial.rotation + role) % 4];
            v.feed.as_mut().unwrap().arm = if name == "desk_p12" && room != "escritorio" {
                Arm::Primary
            } else {
                arm
            };
        }
        let paired = hypothetical.then(|| {
            views
                .each_ref()
                .map(|v| v.feed.as_ref().unwrap().paired_hash())
        });
        let mut result =
            tokio::time::timeout(std::time::Duration::from_secs(15), replay(trial, p, views))
                .await
                .unwrap();
        if let Some(sha) = paired {
            result["scores_sha256"] = json!(sha);
        }
        arms.insert(name.into(), result);
    }
    json!({"pcm":hashes,"arms":arms})
}

pub(super) async fn run<W: WakeEngine>(
    plan: &Plan,
    sources: &[Vec<f32>],
    vad: impl VadEngine,
    wake: W,
    probe: Option<W>,
    traces: impl Write,
    mut observations: impl Write,
) {
    assert!(!plan.trials.is_empty());
    let mut cache = Cache::new(vad, wake, probe, traces);
    let mut prior = None;
    let mut cached: Option<[Input; 4]> = None;
    for (index, t) in plan.trials.iter().enumerate() {
        let key = (t.sample, &t.profile, t.seed);
        let profile = &plan.profiles[&t.profile];
        if prior != Some(key) {
            cached = Some([0, 1, 2, 3].map(|role| {
                let mut input = synthesize(
                    &plan.samples[t.sample],
                    &sources[t.sample],
                    profile,
                    role,
                    t.seed,
                );
                input.feed = Some(cache.resolve(input.pcm.clone()));
                input
            }));
            prior = Some(key);
        }
        let observed = paired(cached.as_ref().unwrap(), t, profile).await;
        writeln!(
            observations,
            "{}",
            json!({"index":index,"observed":observed})
        )
        .unwrap();
    }
    cache.flush();
    observations.flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Profile, ROOMS, Sample};
    use nexa_audiod::dsp::frame_rms;

    struct MarkerVad(usize);

    impl VadEngine for MarkerVad {
        fn reset(&mut self) {
            self.0 = 0;
        }
        fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
            self.0 += 1;
            Ok(if frame_rms(pcm) > 0.004 { 0.74 } else { 0.02 })
        }
    }

    struct MarkerWake(usize, usize);

    impl WakeEngine for MarkerWake {
        fn reset(&mut self) {
            self.0 = 0;
        }
        fn wake_score(&mut self, _pcm: &[f32]) -> Result<f32, AudioError> {
            self.0 += 1;
            Ok(if self.0 == self.1 { 0.4 } else { 0.03 })
        }
    }

    #[test]
    fn cache_binds_every_bit_and_cold_starts_each_distinct_stream() {
        let mut cache = Cache {
            vad: MarkerVad(0),
            wake: MarkerWake(0, 2),
            probe: None,
            writer: vec![],
            entries: BTreeMap::new(),
        };
        let mut samples = vec![0.; 3 * FRAME_SAMPLES];
        let first = cache.resolve(samples.clone().into());
        assert_eq!(first.trace.primary, [0.03, 0.4, 0.03]);
        let second = cache.resolve(samples.clone().into());
        assert!(Arc::ptr_eq(&first.trace, &second.trace));
        samples[FRAME_SAMPLES] = -0.0;
        let other = cache.resolve(samples.clone().into());
        assert_ne!(first.trace.hash, other.trace.hash);
        assert_eq!(first.trace.primary, other.trace.primary);
        assert_eq!(cache.vad.0, 3);
        samples.truncate(2 * FRAME_SAMPLES);
        let short = cache.resolve(samples.into());
        assert_ne!(short.trace.hash, other.trace.hash);
        assert_eq!(cache.entries.len(), 3);
        let mut feed = first;
        for arm in [Arm::Forced, Arm::Silero, Arm::Primary] {
            feed.arm = arm;
            let timeline = Timeline::new(feed.clone());
            let frame = [0.; FRAME_SAMPLES];
            timeline.vad(0, &frame, 1.);
            timeline.wake(0, &frame, 0.9);
            let v = timeline.vad(1, &frame, 1.);
            let w = timeline.wake(1, &frame, 0.9);
            assert_eq!(v, if arm == Arm::Forced { 1. } else { 0.02 });
            assert_eq!(w, if arm == Arm::Primary { 0.4 } else { 0.9 });
        }
    }

    fn fixture(loss: Option<usize>) -> (Plan, Vec<Vec<f32>>) {
        let mut pcm = vec![0.; 112 * FRAME_SAMPLES];
        pcm[30 * FRAME_SAMPLES..44 * FRAME_SAMPLES].fill(0.06);
        let sample = Sample {
            id: "fixture".into(),
            sha256: String::new(),
            onset: 30 * FRAME_SAMPLES,
            end: 44 * FRAME_SAMPLES,
            samples: pcm.len(),
        };
        let p = Profile {
            signal: [1000, 470, 270, 150],
            gain: [1000; 4],
            delay: [0, 1, 2, 1],
            wake: [5; 4],
            score: [740; 4],
            hit: None,
            loss,
            shared_noise: false,
        };
        let trials = [[0, 1, 2, 3], [3, 2, 1, 0]].map(|order| Trial {
            sample: 0,
            profile: "p".into(),
            rotation: 0,
            order,
            seed: 20261215,
        });
        let plan = Plan {
            samples: vec![sample],
            profiles: BTreeMap::from([("p".into(), p)]),
            trials: trials.into(),
        };
        (plan, vec![pcm])
    }

    #[test]
    fn synthetic_pcm_matches_independent_gain_delay_hit_and_seed_wrap_vector() {
        // Python struct.pack("<f") after each operation, hashlib.sha256
        // over the 112 complete f32le blocks. Seed MAX + role 1 wraps to 0.
        let (mut plan, sources) = fixture(None);
        let profile = plan.profiles.get_mut("p").unwrap();
        profile.gain[1] = 1950;
        profile.hit = Some(1);
        let input = synthesize(&plan.samples[0], &sources[0], profile, 1, u32::MAX);
        assert_eq!(input.trigger, 36);
        assert_eq!(
            sha(&input.pcm),
            "e2945948995dd4fb2d121cb0779b1f59586f5548cba0ce3c99828e68890de6ae"
        );
    }

    #[tokio::test]
    async fn fence_drains_exactly_one_sample_even_on_short_inputs() {
        for blocks in [1, 2, 24] {
            let (mut producer, mut consumer) = nexa_audiod::ring::capture_ring_with_frames(blocks);
            let (tx, rx) = oneshot::channel();
            let (notify, armed) = oneshot::channel();
            assert!(tx.send(notify).is_ok());
            arm_fence(&mut producer, &[0.25; FRAME_SAMPLES], rx)
                .await
                .unwrap();
            let marker = armed.await.unwrap();
            let mut pcm = [42.; FRAME_SAMPLES];
            assert_eq!(consumer.try_read(&mut pcm), 1);
            assert_eq!(pcm[0], 0.);
            assert_eq!(pcm[1], 42.);
            assert_eq!(consumer.try_read(&mut pcm), 0);
            tokio::time::timeout(std::time::Duration::from_millis(500), marker.0.notified())
                .await
                .unwrap();
        }
    }

    fn zeros() -> Feed {
        Cache::new(MarkerVad(0), MarkerWake(0, 2), None, vec![])
            .resolve(vec![0.; 3 * FRAME_SAMPLES].into())
    }

    #[test]
    #[should_panic(expected = "PCM misalignment")]
    fn timed_wake_rejects_different_samples_even_for_silence() {
        let timeline = Timeline::new(zeros());
        timeline.vad(0, &[0.; FRAME_SAMPLES], 0.);
        let mut trigger = crate::TimedWake {
            feed: Some(timeline),
            index: 0,
            trigger: 1,
            score: 0.90,
        };
        let mut wrong = [0.; FRAME_SAMPLES];
        wrong[FRAME_SAMPLES - 1] = -0.;
        let _ = trigger.wake_score(&wrong);
    }

    #[test]
    #[should_panic(expected = "PCM misalignment")]
    fn barrier_vad_rejects_different_samples_even_for_silence() {
        let (step, wait) = std::sync::mpsc::channel();
        let (ready, _waiting) = tokio::sync::mpsc::unbounded_channel();
        let mut vad = crate::BarrierVad {
            feed: Some(Timeline::new(zeros())),
            index: 0,
            voiced: vec![false; 3],
            ready,
            step: wait,
        };
        let mut wrong = [0.; FRAME_SAMPLES];
        wrong[0] = -0.;
        step.send(()).unwrap();
        let _ = vad.speech_probability(&wrong);
    }

    #[test]
    #[should_panic(expected = "model call out of phase")]
    fn same_pcm_cannot_mask_advanced_wake_cursor() {
        let timeline = Timeline::new(zeros());
        timeline.vad(0, &[0.; FRAME_SAMPLES], 0.);
        timeline.clone().wake(1, &[0.; FRAME_SAMPLES], 0.);
    }

    #[test]
    #[should_panic(expected = "model call out of phase")]
    fn same_pcm_cannot_mask_repeated_vad_cursor() {
        let timeline = Timeline::new(zeros());
        timeline.vad(0, &[0.; FRAME_SAMPLES], 0.);
        timeline.clone().wake(0, &[0.; FRAME_SAMPLES], 0.);
        timeline.vad(0, &[0.; FRAME_SAMPLES], 0.);
    }

    #[test]
    #[should_panic(expected = "incomplete model calls")]
    fn final_fence_requires_a_matching_wake_even_after_a_detection() {
        let mut feed = zeros();
        feed.arm = Arm::Primary;
        let timeline = Timeline::new(feed);
        let frame = [0.; FRAME_SAMPLES];
        timeline.vad(0, &frame, 0.);
        assert!(timeline.wake(0, &frame, 0.) < 0.4);
        timeline.vad(1, &frame, 0.);
        assert_eq!(timeline.wake(1, &frame, 0.), 0.4);
        timeline.vad(2, &frame, 0.);
        timeline.finish();
    }

    async fn observations(loss: Option<usize>, at: usize) -> Vec<Value> {
        let (plan, sources) = fixture(loss);
        let mut out = Vec::new();
        let mut traces = Vec::new();
        run(
            &plan,
            &sources,
            MarkerVad(0),
            MarkerWake(0, at),
            None,
            &mut traces,
            &mut out,
        )
        .await;
        assert_eq!(std::str::from_utf8(&traces).unwrap().lines().count(), 4);
        let rows = std::str::from_utf8(&out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap()["observed"].clone())
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["pcm"], rows[1]["pcm"]);
        rows
    }

    #[tokio::test]
    async fn full_room_replay_keeps_true_omission_and_synchronized_activations() {
        for r in observations(None, 0).await {
            for arm in ["forced", "silero"] {
                assert_eq!(r["arms"][arm]["publications"].as_array().unwrap().len(), 1);
            }
            let measured = &r["arms"]["primary"];
            assert!(measured["publications"].as_array().unwrap().is_empty());
            assert!(
                ROOMS
                    .iter()
                    .all(|room| measured["counts"][*room]["detected"] == 0)
            );
        }
        for r in observations(None, 36).await {
            let measured = &r["arms"]["primary"];
            assert!(
                ROOMS
                    .iter()
                    .all(|room| measured["counts"][*room]["detected"] == 1)
            );
            assert_eq!(measured["publications"].as_array().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn final_frame_reaches_arbiter_before_withdrawal_or_shutdown() {
        for (loss, frame) in [(Some(0), 40), (None, 112)] {
            for r in observations(loss, frame).await {
                let measured = &r["arms"]["primary"];
                assert_eq!(measured["counts"][ROOMS[0]]["detected"], 1);
                if loss.is_none() {
                    assert!(measured["publications"].as_array().unwrap().is_empty());
                }
            }
        }
    }

    #[test]
    fn simultaneous_probe_never_replaces_a_local_primary_score() {
        let low = f32::from_bits(0.9_f32.to_bits() - 1);
        let ordinary = f32::from_bits(0.4_f32.to_bits() - 1);
        let trace = Trace {
            hash: String::new(),
            vad: vec![0.8; 4],
            primary: vec![0.4, 0.68, ordinary, 0.32],
            probe: vec![0.99, 0.90, 0.90, low],
        };
        let view = Feed {
            arm: Arm::Hypothetical,
            trace: Arc::new(trace),
            pcm: Arc::new([]),
        };
        assert_eq!(
            [0, 1, 2, 3].map(|i| view.score(i, 1.)),
            [0.40, 0.68, 0.90, 0.32]
        );
        let mut base = view.clone();
        base.arm = Arm::Primary;
        assert_ne!(base.paired_hash(), view.paired_hash());
    }

    struct High(usize, bool);
    impl WakeEngine for High {
        fn reset(&mut self) {
            self.0 = 0;
        }
        fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
            self.0 += 1;
            Ok(if self.0 == 36 && self.1 { 0.92 } else { 0.01 })
        }
    }

    #[tokio::test]
    async fn hypothetical_probe_equips_physical_desk_after_role_rotation() {
        let (mut plan, sources) = fixture(None);
        for t in &mut plan.trials {
            t.rotation = 3;
        }
        let mut out = vec![];
        let mut traces = vec![];
        run(
            &plan,
            &sources,
            MarkerVad(0),
            High(0, false),
            Some(High(0, true)),
            &mut traces,
            &mut out,
        )
        .await;
        assert_eq!(std::str::from_utf8(&traces).unwrap().lines().count(), 4);
        for line in std::str::from_utf8(&out).unwrap().lines() {
            let arms = serde_json::from_str::<Value>(line).unwrap()["observed"]["arms"].clone();
            let ordinary = &arms["primary"];
            let desk = &arms["desk_p12"];
            let all = &arms["all_p12"];
            assert!(ordinary["publications"].as_array().unwrap().is_empty());
            assert_eq!(desk["publications"][0]["room"], "escritorio");
            for role in 0..4 {
                let room = ROOMS[(role + 3) % 4];
                assert_eq!(
                    desk["counts"][room]["detected"],
                    usize::from(room == "escritorio")
                );
                assert_eq!(all["counts"][room]["detected"], 1);
                let expected = if room == "escritorio" { all } else { ordinary };
                assert_eq!(desk["scores_sha256"][role], expected["scores_sha256"][role]);
            }
        }
    }
}
