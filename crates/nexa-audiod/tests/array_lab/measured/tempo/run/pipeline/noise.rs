//! PR7. Only the post-gain noise amplitude varies. The real PR5 mixer
//! supplies the sign stream and checks the unmodified waveform bit by bit.
use super::*;
use crate::{Profile, Sample};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Noise {
    Gain,
    Flat,
    Swap,
}

const PROBES: [Noise; 3] = [Noise::Gain, Noise::Flat, Noise::Swap];

impl Noise {
    fn amplitude(self, p: &Profile, role: usize) -> f32 {
        let gain = match self {
            Self::Gain => p.gain[role],
            Self::Flat => 1000,
            Self::Swap => p.gain[[1, 0, 2, 3][role]],
        };
        (f32::from(gain) / 1000.) * 0.002
    }
}

fn mixture(
    sample: &Sample,
    source: &[f32],
    p: &Profile,
    role: usize,
    seed: u32,
    noise: Noise,
) -> Input {
    assert_eq!(p.gain, [550, 1950, 1100, 1000]);
    assert_eq!(p.signal, [1000, 470, 270, 150]);
    assert_eq!(p.delay, [0, 1, 2, 1]);
    assert!(!p.shared_noise && p.loss.is_none() && p.hit.is_none());
    let mut original = synthesize(sample, source, p, role, seed);
    let signs = synthesize(sample, &vec![0.; source.len()], p, role, seed);
    let gain = f32::from(p.gain[role]) / 1000.;
    let factor = f32::from(p.signal[role]) / 1000.;
    let delay = p.delay[role] * FRAME_SAMPLES;
    let target = noise.amplitude(p, role);
    let pre = target / gain;
    assert_eq!((gain * pre).to_bits(), target.to_bits());
    assert_eq!(original.pcm.len(), source.len());
    assert_eq!(signs.pcm.len(), source.len());
    let mut changed = false;
    for (i, sample) in Arc::make_mut(&mut original.pcm).iter_mut().enumerate() {
        let x = i.checked_sub(delay).map_or(0., |t| source[t]) * factor;
        let sign = signs.pcm[i];
        assert_eq!(sign.abs().to_bits(), (gain * 0.002).to_bits());
        let control = gain * (x + 0.002_f32.copysign(sign));
        assert_eq!(control.to_bits(), sample.to_bits(), "changed control");
        let value = gain * (x + pre.copysign(sign));
        assert!((-1.0..=1.).contains(&value), "clipped mixture");
        changed |= value.to_bits() != control.to_bits();
        *sample = value;
    }
    assert_eq!(changed, target != Noise::Gain.amplitude(p, role));
    original
}

fn rotation(sample: usize) -> usize {
    3 * ((sample + sample / 24) % 2)
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
#[tokio::test(flavor = "current_thread")]
#[ignore = "PR7. Run tests-v2/voice_lab/array_noise.py with the sealed PR5-A cache"]
async fn synthetic_array_noise() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};

    let root = path("NEXA_TEMPO_ROOT");
    assert_eq!(root.canonicalize().unwrap(), root);
    assert!(!root.ancestors().any(|p| p.join(".git").exists()));
    let cache = path("NEXA_TEMPO_CACHE");
    let out = path("NEXA_TEMPO_OUT");
    private(&root, &cache);
    private(&root, &out);
    assert_ne!(cache, out);
    let matrix = Matrix::load(&root, &cache, &argument("NEXA_TEMPO_PLAN_SHA256"));
    let controls = lines::<Link>(&checked(
        &cache.join("links.jsonl"),
        &argument("NEXA_TEMPO_LINKS_SHA256"),
    ));
    assert_eq!(controls.len(), matrix.plan.trials.len());
    let mut prior = BTreeMap::new();
    for m in lines::<Motion>(&checked(
        &cache.join("trace.jsonl"),
        &argument("NEXA_TEMPO_TRACE_SHA256"),
    )) {
        m.validate();
        assert!(prior.insert(m.pcm_sha256.clone(), m).is_none());
    }
    init_cpu().unwrap();
    let models = root.join("assets/models");
    let vad = Silero::open(&models.join("vad/silero_vad.onnx")).unwrap();
    let bank =
        std::array::from_fn(|_| OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap());
    let mut session = Session::new(vad, bank);
    let mut traces = BTreeMap::new();
    let writer = |name: &str| std::io::BufWriter::new(output(&out.join(name)));
    let mut trace = writer("trace.jsonl");
    let mut links = writer("links.jsonl");
    let mut observed = writer("observed.jsonl");
    let profile = &matrix.plan.profiles["gain"];
    for (i, sample) in matrix.plan.samples.iter().enumerate() {
        let index = i * 4 + 1;
        let t = &matrix.plan.trials[index];
        assert_eq!(t.profile, "gain");
        assert_eq!((t.sample, controls[index].index), (i, index));
        let rotation = rotation(i);
        for noise in PROBES {
            let inputs = std::array::from_fn(|role| {
                mixture(sample, &matrix.waves[i], profile, role, t.seed, noise)
            });
            let keys = inputs.each_ref().map(|input| sha(&input.pcm));
            for (role, (key, input)) in keys.iter().zip(&inputs).enumerate() {
                let motion = traces.entry(key.clone()).or_insert_with(|| {
                    let motion = session.measure(&input.pcm);
                    assert_eq!(*key, motion.pcm_sha256);
                    serde_json::to_writer(&mut trace, &motion).unwrap();
                    writeln!(trace).unwrap();
                    motion
                });
                if noise == Noise::Gain {
                    assert_eq!(key, &controls[index].pcm_sha256[role]);
                    assert!(*motion == prior[key], "detector control drift");
                }
            }
            let link = json!({"index":index,"noise":noise,"pcm_sha256":keys});
            writeln!(links, "{link}").unwrap();
            let motions = keys.each_ref().map(|k| &traces[k]);
            let channels = Channels::rotate(&inputs, motions, rotation);
            for reverse in [false, true] {
                let mut order = t.order.map(|role| (role + rotation) % 4);
                let mut arms = [Policy::AllPr6r, Policy::AllPr6d];
                if reverse {
                    order.reverse();
                    arms.reverse();
                }
                for arm in arms {
                    let mut row =
                        tokio::time::timeout(Duration::from_secs(8), channels.trial(arm, order))
                            .await
                            .unwrap();
                    row["index"] = json!(index);
                    row["rotation"] = json!(rotation);
                    row["reverse"] = json!(reverse);
                    row["noise"] = json!(noise);
                    writeln!(observed, "{row}").unwrap();
                }
            }
        }
        trace.flush().unwrap();
        links.flush().unwrap();
        observed.flush().unwrap();
    }
}

#[test]
fn fixed_levels_and_signs_keep_control_geometry() {
    let n = FRAME_SAMPLES * 12;
    let sample = Sample {
        id: "stub".into(),
        sha256: String::new(),
        samples: n,
        onset: FRAME_SAMPLES,
        end: n,
    };
    let p = Profile {
        delay: [0, 1, 2, 1],
        gain: [550, 1950, 1100, 1000],
        signal: [1000, 470, 270, 150],
        hit: None,
        loss: None,
        wake: [5; 4],
        score: [740; 4],
        shared_noise: false,
    };
    let mut source = vec![0.; n];
    source[sample.onset] = 1.;
    source[sample.onset + 1] = -1.;
    for role in 0..4 {
        let base = synthesize(&sample, &source, &p, role, 29);
        let first = sample.onset + p.delay[role] * FRAME_SAMPLES;
        for noise in PROBES {
            let altered = mixture(&sample, &source, &p, role, 29, noise);
            assert_eq!(altered.voiced, base.voiced);
            assert_eq!(altered.trigger, base.trigger);
            assert_eq!(altered.pcm.len(), base.pcm.len());
            assert!(altered.pcm[first] > 0.1 && altered.pcm[first + 1] < -0.1);
            let expected = match noise {
                Noise::Gain => [1100, 3900, 2200, 2000][role],
                Noise::Flat => 2000,
                Noise::Swap => [3900, 1100, 2200, 2000][role],
            };
            for (x, y) in base.pcm[..first].iter().zip(&altered.pcm[..first]) {
                assert_eq!(x.is_sign_negative(), y.is_sign_negative());
                assert_eq!((y.abs() * 1e6).round() as usize, expected);
            }
            let same = match noise {
                Noise::Gain => true,
                Noise::Flat => role == 3,
                Noise::Swap => role >= 2,
            };
            assert_eq!(base.pcm == altered.pcm, same);
        }
    }
}

#[test]
fn every_text_crosses_the_two_balanced_rotations() {
    for text in 0..24 {
        let order = [text, text + 24, text + 48].map(rotation);
        assert_eq!(order[0], order[2]);
        assert_eq!(order[0] + order[1], 3);
    }
    for voice in 0..3 {
        assert_eq!(
            (0..24).filter(|i| rotation(24 * voice + i) == 0).count(),
            12
        );
    }
}
