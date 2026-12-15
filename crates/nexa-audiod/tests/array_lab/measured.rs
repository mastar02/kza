//! One causal CPU pass per distinct synthetic mixture, reused across roles,
//! rotations and arrival orders. No model input is derived from outcomes.
use std::collections::BTreeMap;
use std::future::Future;
use std::io::Write;
use std::sync::Arc;
use std::task::{Context, Wake, Waker};

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::ring::CaptureProducer;
use nexa_audiod::traits::{AudioError, VadEngine, WakeEngine};
use ring::digest::{Context as Hasher, SHA256};
use serde_json::{Value, json};
use tokio::sync::{Notify, oneshot};

use super::{Input, Plan, Trial, replay, synthesize};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arm {
    Forced,
    Silero,
    Primary,
}

pub(super) struct Trace {
    hash: String,
    vad: Vec<f32>,
    primary: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct Feed {
    pub(super) arm: Arm,
    trace: Arc<Trace>,
    pcm: Arc<[f32]>,
}

impl Feed {
    pub(super) fn vad(&self, index: usize, samples: &[f32], proxy: f32) -> f32 {
        // The room must consume exactly the same samples, in order. The two
        // inference callbacks see the same frame in runtime::infer_frame.
        let start = index * FRAME_SAMPLES;
        let expected = &self.pcm[start..start + FRAME_SAMPLES];
        assert!(
            samples
                .iter()
                .map(|f| f.to_bits())
                .eq(expected.iter().map(|f| f.to_bits()))
        );
        match self.arm {
            Arm::Forced => proxy,
            _ => self.trace.vad[index],
        }
    }

    pub(super) fn wake(&self, index: usize, forced: f32) -> f32 {
        match self.arm {
            Arm::Primary => self.trace.primary[index],
            _ => forced,
        }
    }
}

fn sha(pcm: &[f32]) -> String {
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
    let mut encoded = String::with_capacity(64);
    for x in hash.finish().as_ref() {
        use std::fmt::Write as _;
        write!(encoded, "{x:02x}").unwrap();
    }
    encoded
}

struct Cache<V, W, T> {
    vad: V,
    wake: W,
    writer: T,
    entries: BTreeMap<String, Arc<Trace>>,
}

impl<V: VadEngine, W: WakeEngine, T: Write> Cache<V, W, T> {
    fn resolve(&mut self, pcm: Arc<[f32]>) -> Feed {
        let key = sha(&pcm);
        let trace =
            self.entries.entry(key.clone()).or_insert_with(|| {
                self.vad.reset();
                self.wake.reset();
                let mut trace = Trace {
                    hash: key,
                    vad: vec![],
                    primary: vec![],
                };
                for frame in pcm.as_chunks::<FRAME_SAMPLES>().0 {
                    let v = self.vad.speech_probability(frame).unwrap();
                    let p = self.wake.wake_score(frame).unwrap();
                    assert!((0.0..=1.0).contains(&v) && (0.0..=1.0).contains(&p));
                    assert!(self.wake.additional_score().is_none());
                    trace.vad.push(v);
                    trace.primary.push(p);
                }
                let bits = |s: &[f32]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                writeln!(self.writer, "{}", json!({
                "pcm_sha256":trace.hash,"vad":bits(&trace.vad),"primary":bits(&trace.primary),
            })).unwrap();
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
    let mut reserve = std::pin::pin!(producer.push(&pcm[..capacity]));
    assert!(
        reserve
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
    notify.send(done).map_err(|_| AudioError::Unavailable)
}

async fn paired(inputs: &[Input; 4], trial: &Trial, p: &super::Profile) -> Value {
    let mut arms = serde_json::Map::new();
    let hashes = inputs
        .each_ref()
        .map(|v| &v.feed.as_ref().unwrap().trace.hash);
    for (name, arm) in [
        ("forced", Arm::Forced),
        ("silero", Arm::Silero),
        ("primary", Arm::Primary),
    ] {
        let mut views = inputs.clone();
        for v in &mut views {
            v.feed.as_mut().unwrap().arm = arm;
        }
        let result =
            tokio::time::timeout(std::time::Duration::from_secs(15), replay(trial, p, views))
                .await
                .unwrap();
        arms.insert(name.into(), result);
    }
    json!({"pcm":hashes,"arms":arms})
}

pub(super) async fn run(
    plan: &Plan,
    sources: &[Vec<f32>],
    vad: impl VadEngine,
    wake: impl WakeEngine,
    traces: impl Write,
    mut observations: impl Write,
) {
    assert!(!plan.trials.is_empty());
    let mut cache = Cache {
        vad,
        wake,
        writer: traces,
        entries: BTreeMap::new(),
    };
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
    cache.writer.flush().unwrap();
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
            let v = feed.vad(1, &[0.; FRAME_SAMPLES], 1.);
            let w = feed.wake(1, 0.9);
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

    async fn observations(loss: Option<usize>, at: usize) -> Vec<Value> {
        let (plan, sources) = fixture(loss);
        let mut out = Vec::new();
        let mut traces = Vec::new();
        run(
            &plan,
            &sources,
            MarkerVad(0),
            MarkerWake(0, at),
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
}
