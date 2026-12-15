//! Two independent synthetic origins and a shared, reproducible noise floor.
//! This module cannot open a playback device or dispatch a command.
use std::io::Write;
use std::sync::Arc;

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::traits::{VadEngine, WakeEngine};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Input, Profile, Sample, Trial, measured};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    samples: Vec<Sample>,
    profile: Profile,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scene {
    a: Option<usize>,
    b: Option<usize>,
    shift_b: usize,
    frames: usize,
    seed: u32,
    trials: Vec<Trial>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Origin {
    Tune,
    Guard,
    Media,
}

fn origin(id: &str) -> Option<Origin> {
    let mut parts = id.split('-');
    let split = parts.next()?;
    let voice = parts.next()?;
    let index = parts.next()?;
    let profile = parts.next()?;
    if !matches!(voice, "0" | "1" | "2")
        || index.len() != 3
        || !index.bytes().all(|v| v.is_ascii_digit())
        || parts.next().is_some()
    {
        return None;
    }
    match (split, index.parse::<u8>().ok()?, profile) {
        ("tune", 17..=57, "0") => Some(Origin::Tune),
        ("guard", 0..=47, "0") => Some(Origin::Guard),
        ("guard", 39..=41, "3") => Some(Origin::Media),
        _ => None,
    }
}

impl Plan {
    #[cfg(all(target_os = "linux", feature = "hardware"))]
    pub(super) fn load(&self, tune: &std::path::Path, guard: &std::path::Path) -> Vec<Vec<f32>> {
        self.samples
            .iter()
            .map(|s| {
                let bank = if origin(&s.id).unwrap() == Origin::Tune {
                    tune
                } else {
                    guard
                };
                s.load_wave(bank)
            })
            .collect()
    }

    fn check(&self, scene: &Scene) {
        assert!(scene.a.is_some() || scene.b.is_some());
        assert!(matches!(scene.shift_b, 0 | 16));
        assert!(self.profile.loss.is_none() && self.profile.hit.is_none());
        assert_eq!(self.profile.signal, [1000, 470, 270, 150]);
        assert_eq!(self.profile.delay, [0, 1, 2, 1]);
        if let Some(i) = scene.a {
            assert!(matches!(
                origin(&self.samples[i].id),
                Some(Origin::Tune | Origin::Guard)
            ));
        }
        if let Some(i) = scene.b {
            assert_eq!(origin(&self.samples[i].id), Some(Origin::Media));
        }
        assert_eq!(scene.trials.len(), 8);
    }
}

fn levels(samples: &[f32]) -> Value {
    let mut sum = 0.;
    let mut peak = 0_f32;
    let mut saturated = 0;
    for &s in samples {
        assert!(s.is_finite());
        sum += f64::from(s).powi(2);
        peak = peak.max(s.abs());
        saturated += usize::from(s.abs() >= 1.);
    }
    json!({
        "sha256":measured::sha(samples),
        "rms_ppm":((sum / samples.len() as f64).sqrt()*1_000_000.).round() as u64,
        "peak_ppm":(f64::from(peak)*1_000_000.).round() as u64,
        "saturated":saturated,
    })
}

fn channel(
    scene: &Scene,
    profile: &Profile,
    sources: &[Vec<f32>],
    role: usize,
) -> (Arc<[f32]>, Value) {
    let n = scene.frames * FRAME_SAMPLES;
    let render = |source: Option<usize>, shift: usize, relative: usize, volume: f32| {
        let mut channel = vec![0.; n];
        let energy = source.map(|i| {
            let offset = (shift + profile.delay[relative]) * FRAME_SAMPLES;
            let gain = f32::from(profile.signal[relative]) / 1000. * volume;
            let original = &sources[i];
            for (dest, sample) in channel[offset..offset + original.len()]
                .iter_mut()
                .zip(original)
            {
                *dest = gain * sample;
            }
            levels(&channel)
        });
        (channel, energy)
    };
    let (a, left) = render(scene.a, 8, role, 1.);
    let (b, right) = render(scene.b, scene.shift_b, (role + 2) % 4, 0.75);
    let mut rng = scene.seed.wrapping_add(role as u32).max(1);
    let mut noise = Vec::with_capacity(n);
    let mut pcm = Vec::with_capacity(n);
    let mut peak = 0_f32;
    for (x, y) in a.into_iter().zip(b) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let z = if rng & 1 == 0 { 0.002 } else { -0.002 };
        let mixed = x + y + z;
        peak = peak.max(mixed.abs());
        noise.push(z);
        pcm.push(mixed.clamp(-1., 1.));
    }
    let summary = json!({"a":left,"b":right,"noise":levels(&noise),"mixed":levels(&pcm),
        "preclip_peak_ppm":(f64::from(peak)*1_000_000.).round() as u64});
    (pcm.into(), summary)
}

pub(super) async fn run<W: WakeEngine>(
    plan: &Plan,
    sources: &[Vec<f32>],
    models: (impl VadEngine, W, W),
    traces: impl Write,
    mut out: impl Write,
) {
    let (vad, primary, probe) = models;
    let mut cache = measured::Cache::new(vad, primary, Some(probe), traces);
    let max = sources
        .iter()
        .map(|s| s.len() / FRAME_SAMPLES)
        .max()
        .unwrap()
        + 18;
    for (i, scene) in plan.scenes.iter().enumerate() {
        plan.check(scene);
        assert!((24..=max).contains(&scene.frames));
        let mut levels = Vec::new();
        let inputs = [0, 1, 2, 3].map(|role| {
            let (pcm, data) = channel(scene, &plan.profile, sources, role);
            levels.push(data);
            Input {
                feed: Some(cache.resolve(pcm.clone())),
                pcm,
                // Unused by all three real-score arms. No forced trigger or
                // reference VAD is recorded or applied to these controls.
                voiced: vec![false; scene.frames],
                trigger: 0,
                score: 0.,
            }
        });
        let mut trials = Vec::new();
        for t in &scene.trials {
            let mut raw = measured::paired(&inputs, t, &plan.profile).await;
            for v in raw["arms"].as_object_mut().unwrap().values_mut() {
                v.as_object_mut().unwrap().remove("signals");
            }
            raw["rotation"] = json!(t.rotation);
            raw["order"] = json!(t.order);
            trials.push(raw);
        }
        writeln!(
            out,
            "{}",
            json!({"scene":i,"levels":levels,"trials":trials})
        )
        .unwrap();
    }
    cache.flush();
    out.flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;

    fn fixture() -> (Plan, Vec<Vec<f32>>) {
        let samples = ["tune-1-017-0", "guard-0-041-3"].map(|id| Sample {
            id: id.into(),
            sha256: String::new(),
            onset: 8 * FRAME_SAMPLES,
            end: 14 * FRAME_SAMPLES,
            samples: 36 * FRAME_SAMPLES,
        });
        let profile = Profile {
            signal: [1000, 470, 270, 150],
            gain: [1000; 4],
            delay: [0, 1, 2, 1],
            wake: [5; 4],
            score: [740; 4],
            hit: None,
            loss: None,
            shared_noise: false,
        };
        let trials = (0..8)
            .map(|i| Trial {
                sample: 0,
                rotation: i / 2,
                profile: "clear".into(),
                order: if i % 2 == 0 {
                    [0, 1, 2, 3]
                } else {
                    [3, 2, 1, 0]
                },
                seed: 123,
            })
            .collect();
        let scene = Scene {
            a: Some(0),
            b: Some(1),
            shift_b: 0,
            frames: 46,
            seed: 123,
            trials,
        };
        let mut pcm = vec![vec![0.; 36 * FRAME_SAMPLES]; 2];
        pcm[0][8 * FRAME_SAMPLES..14 * FRAME_SAMPLES].fill(0.1);
        pcm[1][8 * FRAME_SAMPLES..14 * FRAME_SAMPLES].fill(0.2);
        (
            Plan {
                samples: samples.into(),
                profile,
                scenes: vec![scene],
            },
            pcm,
        )
    }

    #[test]
    fn only_frozen_control_indices_are_valid() {
        assert_eq!(origin("guard-0-000-0"), Some(Origin::Guard));
        assert_eq!(origin("guard-2-039-3"), Some(Origin::Media));
        assert_eq!(origin("tune-1-057-0"), Some(Origin::Tune));
        for bad in [
            "tune-0-016-0",
            "guard-0-038-3",
            "guard-3-041-3",
            "guard-0-048-0",
            "tune-1-058-0",
            "tune-0-017-1",
            "guard-1-000-0.xyz",
            "tune-1-10-0",
        ] {
            assert_eq!(origin(bad), None);
        }
    }

    #[test]
    fn paired_origins_keep_levels_timing_and_noise_identical_when_muted() {
        let (mut plan, pcm) = fixture();
        let p = &plan.profile;
        let scene = &mut plan.scenes[0];
        let (x, mix) = channel(scene, p, &pcm, 0);
        let (y, opposite) = channel(scene, p, &pcm, 2);
        // Python f32le vectors with the two staggered origins, opposite
        // relative delays, B scaled by 0.75 and the shared xorshift bed.
        assert_eq!(
            measured::sha(&x),
            "7b4be17e754c0cfd9ae85aba2a8bf93575a9defa328ae523729dd5582d1254ee"
        );
        assert_eq!(
            measured::sha(&y),
            "4ad4362d7cdf73ef9b97d2283eaaa39a03a3d31509b06b3623a263c07ec5d495"
        );
        assert!(x[16 * FRAME_SAMPLES] > 0.097 && y[8 * FRAME_SAMPLES] > 0.147);
        assert!(x[15 * FRAME_SAMPLES] < 0.05 && y[7 * FRAME_SAMPLES] < 0.01);
        assert!(mix["a"]["rms_ppm"].as_u64() > opposite["a"]["rms_ppm"].as_u64());
        assert!(mix["b"]["rms_ppm"].as_u64() < opposite["b"]["rms_ppm"].as_u64());
        scene.a = None;
        let (_, b) = channel(scene, p, &pcm, 0);
        assert!(b["a"].is_null());
        assert_eq!(mix["b"], b["b"]);
        scene.a = Some(0);
        scene.b = None;
        let (_, a) = channel(scene, p, &pcm, 0);
        assert_eq!(mix["a"], a["a"]);
        assert!(a["b"].is_null());
        assert_eq!(a["noise"], b["noise"]);
        assert_eq!(a["noise"], mix["noise"]);
        assert_eq!(mix["noise"]["rms_ppm"], 2000);
        assert_eq!(mix["mixed"]["saturated"], 0);
    }

    #[test]
    fn clipping_is_recorded_without_normalizing_the_origins() {
        let (plan, mut pcm) = fixture();
        pcm[0].fill(0.99);
        pcm[1].fill(0.98);
        let (wave, levels) = channel(&plan.scenes[0], &plan.profile, &pcm, 0);
        assert_eq!(
            measured::sha(&wave),
            "d338b783939a8f0a03e8eae695e095db195123eafd58e6bcf9f9d06f80a16735"
        );
        assert_eq!(levels["a"]["saturated"], 0);
        assert_eq!(levels["b"]["saturated"], 0);
        assert_eq!(levels["mixed"]["saturated"], 30 * FRAME_SAMPLES);
        assert!(levels["preclip_peak_ppm"].as_u64().unwrap() > 1_000_000);
        assert!(wave.iter().all(|v| v.abs() <= 1.));
    }

    struct Silent;
    impl VadEngine for Silent {
        fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
            Ok(0.8)
        }
    }
    impl WakeEngine for Silent {
        fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
            Ok(0.)
        }
    }

    #[tokio::test]
    async fn no_forced_wake_or_control_labels_in_the_eight_replays() {
        let (plan, pcm) = fixture();
        let mut rows = vec![];
        let mut traces = vec![];
        run(
            &plan,
            &pcm,
            (Silent, Silent, Silent),
            &mut traces,
            &mut rows,
        )
        .await;
        assert_eq!(std::str::from_utf8(&traces).unwrap().lines().count(), 4);
        let scene = serde_json::from_slice::<Value>(&rows).unwrap();
        let views = scene["trials"].as_array().unwrap();
        assert_eq!(views.len(), 8);
        for (trial, expected) in views.iter().zip(&plan.scenes[0].trials) {
            assert_eq!(trial["rotation"], expected.rotation);
            assert_eq!(trial["order"], json!(expected.order));
            for arm in trial["arms"].as_object().unwrap().values() {
                assert!(arm.get("signals").is_none());
                assert!(arm["publications"].as_array().unwrap().is_empty());
                for count in arm["counts"].as_object().unwrap().values() {
                    assert_eq!(count["detected"], 0);
                }
            }
        }
    }
}
