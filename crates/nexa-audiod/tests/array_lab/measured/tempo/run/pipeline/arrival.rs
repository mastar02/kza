//! PR8. Within-frame delays and signed reflections on one synthetic source.
//! Policy::Desk uses the PR5-B synthetic approver, never ASR or home actions.
use super::*;
use crate::{Profile, Sample};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mix {
    Frames,
    Direct,
    Attenuated,
    Echo,
    Skew,
}

const MIXES: [Mix; 5] = [
    Mix::Frames,
    Mix::Direct,
    Mix::Attenuated,
    Mix::Echo,
    Mix::Skew,
];

impl Mix {
    // All offsets are samples of the source at 16 kHz, before gain and noise.
    fn delays(self, role: usize) -> (usize, Option<(usize, usize)>) {
        let direct = match self {
            Self::Frames => [0, 1280, 2560, 1280],
            Self::Direct | Self::Attenuated | Self::Echo => [0, 112, 272, 432],
            Self::Skew => [224, 112, 352, 672],
        };
        let echoes = matches!(self, Self::Echo | Self::Skew)
            .then_some(([113, 163, 229, 281][role], [347, 461, 557, 631][role]));
        (direct[role], echoes)
    }

    fn channel(
        self,
        sample: &Sample,
        source: &[f32],
        p: &Profile,
        role: usize,
        seed: u32,
    ) -> Input {
        assert_eq!(FRAME_SAMPLES, 1280);
        assert_eq!(p.gain, [550, 1950, 1100, 1000]);
        assert_eq!(p.signal, [1000, 470, 270, 150]);
        assert_eq!(p.delay, [0, 1, 2, 1]);
        assert!(!p.shared_noise && p.loss.is_none() && p.hit.is_none());
        assert_eq!(source.len(), sample.samples, "source length");
        assert!(source.len().is_multiple_of(FRAME_SAMPLES), "partial frame");
        assert!(
            source.iter().all(|x| (-1.0..=1.).contains(x)),
            "source range"
        );
        let (d, echoes) = self.delays(role);
        let lag = d + echoes.map_or(0, |(_, b)| b);
        assert!(
            sample.onset < sample.end && sample.end <= source.len().saturating_sub(lag),
            "insufficient tail"
        );
        let gain = f32::from(p.gain[role]) / 1000.;
        let factor = f32::from(p.signal[role]) / 1000.;
        // Ask the sealed mixer for its signs at n (never at n - d). Recover
        // +/-0.002 directly, avoiding a second round through gain division.
        let mut input = synthesize(sample, &vec![0.; source.len()], p, role, seed);
        assert_eq!(input.pcm.len(), source.len());
        input.trigger = input.voiced.len();
        input.score = 0.;
        for (n, y) in Arc::make_mut(&mut input.pcm).iter_mut().enumerate() {
            let at = |k| n.checked_sub(d + k).map_or(0., |i| source[i]);
            let voice = if let Some((a, b)) = echoes {
                (0.75 * at(0) + 0.1875 * at(a)) - 0.0625 * at(b)
            } else if self == Self::Attenuated {
                0.75 * at(0)
            } else {
                at(0)
            };
            assert_eq!(y.abs().to_bits(), (gain * 0.002).to_bits());
            let noise = 0.002_f32.copysign(*y);
            *y = gain * (factor * voice + noise);
            assert!((-1.0..=1.).contains(y), "clipped mixture");
        }
        if self == Self::Frames {
            let control = synthesize(sample, source, p, role, seed);
            assert!(
                input
                    .pcm
                    .iter()
                    .zip(&*control.pcm)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "PR5 control drift"
            );
        }
        input
    }
}

fn room_order(roles: [usize; 4], rotation: usize, reverse: bool) -> [usize; 4] {
    let mut rooms = roles.map(|role| (role + rotation) % 4);
    if reverse {
        rooms.reverse();
    }
    rooms
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
#[tokio::test(flavor = "current_thread")]
#[ignore = "PR8. Synthetic verifier, sealed PR5-A inputs. See ARRAY_ARRIVAL.md"]
async fn synthetic_array_arrival() {
    use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};

    let root = path("NEXA_TEMPO_ROOT");
    assert_eq!(root.canonicalize().unwrap(), root);
    assert!(root.ancestors().all(|p| {
        p.join(".git")
            .symlink_metadata()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    }));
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
    let mut used = BTreeSet::new();
    for (index, link) in controls.iter().enumerate() {
        assert_eq!(link.index, index);
        for key in &link.pcm_sha256 {
            used.insert(key);
            assert_eq!(
                prior[key].vad.len() * FRAME_SAMPLES,
                matrix.waves[index / 4].len()
            );
        }
    }
    assert_eq!(prior.len(), used.len());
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
    let mut emitted = 0;
    for (i, sample) in matrix.plan.samples.iter().enumerate() {
        let index = i * 4 + 1;
        let t = &matrix.plan.trials[index];
        assert_eq!(t.profile, "gain");
        assert_eq!(t.sample, i);
        for mix in MIXES {
            let inputs = std::array::from_fn(|role| {
                mix.channel(sample, &matrix.waves[i], profile, role, t.seed)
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
                if mix == Mix::Frames {
                    assert_eq!(key, &controls[index].pcm_sha256[role]);
                    assert!(*motion == prior[key], "detector control drift");
                }
            }
            let link = json!({"index":index,"mix":mix,"pcm_sha256":keys});
            writeln!(links, "{link}").unwrap();
            let motions = keys.each_ref().map(|k| &traces[k]);
            for rotation in 0..4 {
                let channels = Channels::rotate(&inputs, motions, rotation);
                for reverse in [false, true] {
                    let order = room_order(t.order, rotation, reverse);
                    let mut row = tokio::time::timeout(
                        Duration::from_secs(8),
                        channels.trial(Policy::Desk, order),
                    )
                    .await
                    .unwrap();
                    row["index"] = json!(index);
                    row["rotation"] = json!(rotation);
                    row["reverse"] = json!(reverse);
                    row["mix"] = json!(mix);
                    writeln!(observed, "{row}").unwrap();
                    emitted += 1;
                }
            }
        }
        trace.flush().unwrap();
        links.flush().unwrap();
        observed.flush().unwrap();
    }
    assert_eq!(emitted, 2880);
}

fn fixture() -> (Sample, Profile, Vec<f32>) {
    let sample = Sample {
        id: "stub".into(),
        sha256: String::new(),
        samples: 92 * FRAME_SAMPLES,
        onset: 17 * FRAME_SAMPLES - 1,
        end: 19 * FRAME_SAMPLES,
    };
    let profile = Profile {
        delay: [0, 1, 2, 1],
        gain: [550, 1950, 1100, 1000],
        signal: [1000, 470, 270, 150],
        hit: None,
        loss: None,
        wake: [5; 4],
        score: [740; 4],
        shared_noise: false,
    };
    let mut source = vec![0.; sample.samples];
    source[sample.onset] = 0.5;
    source[sample.onset + 1] = -0.5;
    (sample, profile, source)
}

#[test]
fn signed_impulses_cross_a_frame_with_exact_offsets_and_unchanged_background() {
    let (sample, p, source) = fixture();
    let zero = vec![0.; sample.samples];
    for (role, signs) in [
        "+++-+----++-",
        "---+-++-+---",
        "+++-+++---++",
        "+++++-----+-",
    ]
    .into_iter()
    .enumerate()
    {
        let gain = [0.55_f32, 1.95, 1.1, 1.][role];
        let factor = [1.0_f32, 0.47, 0.27, 0.15][role];
        let baseline = synthesize(&sample, &zero, &p, role, 29);
        for (x, s) in baseline.pcm.iter().zip(signs.bytes()) {
            assert_eq!(x.is_sign_negative(), s == b'-');
        }
        for mix in MIXES {
            let wave = mix.channel(&sample, &source, &p, role, 29);
            let d = match mix {
                Mix::Frames => [0, 1280, 2560, 1280][role],
                Mix::Skew => [224, 112, 352, 672][role],
                _ => [0, 112, 272, 432][role],
            };
            // Scatter the impulse response instead of reading delayed taps.
            let mut expected = baseline.pcm.to_vec();
            let direct = if matches!(mix, Mix::Frames | Mix::Direct) {
                1.
            } else {
                0.75
            };
            let mut taps = vec![(d, direct)];
            if matches!(mix, Mix::Echo | Mix::Skew) {
                taps.push((d + [113, 163, 229, 281][role], 3. / 16.));
                taps.push((d + [347, 461, 557, 631][role], -1. / 16.));
            }
            for (lag, weight) in taps {
                for (k, v) in [0.5, -0.5].into_iter().enumerate() {
                    let i = sample.onset + lag + k;
                    let noise = 0.002_f32.copysign(expected[i]);
                    expected[i] = gain * (factor * (weight * v) + noise);
                }
            }
            assert_eq!(sha(&wave.pcm), sha(&expected), "{mix:?} role {role}");
            assert_eq!(wave.pcm.len(), source.len());
            assert!(wave.feed.is_none() && !wave.voiced.contains(&true));
            assert_eq!(
                (wave.score, wave.trigger),
                (0., source.len() / FRAME_SAMPLES)
            );
        }
    }
}

#[test]
fn overlapping_reflections_add_to_the_direct_sample_before_gain() {
    let (sample, p, mut source) = fixture();
    let n = sample.onset + 461;
    for (i, amplitude) in [(n, 27147_i16), (n - 163, -9327), (n - 461, 10805)] {
        source[i] = f32::from(amplitude) / 32768.;
    }
    let voice = (12 * 27147 - 3 * 9327 - 10805) as f32 / 524288.;
    let y = Mix::Echo.channel(&sample, &source, &p, 1, 29);
    let expected = 1.95_f32
        * (0.47 * voice
            + 0.002_f32
                .copysign(synthesize(&sample, &vec![0.; sample.samples], &p, 1, 29).pcm[n + 112]));
    assert_eq!(y.pcm[n + 112].to_bits(), expected.to_bits());
}

#[test]
fn sealed_mix_order_and_room_permutations_keep_tempo_only_at_the_desk() {
    assert_eq!(
        json!(MIXES),
        json!(["frames", "direct", "attenuated", "echo", "skew"])
    );
    let order = [2, 0, 3, 1];
    for (i, forward) in [order, [3, 1, 0, 2], [0, 2, 1, 3], [1, 3, 2, 0]]
        .into_iter()
        .enumerate()
    {
        assert_eq!(room_order(order, i, false), forward);
        let [a, b, c, d] = forward;
        assert_eq!(room_order(order, i, true), [d, c, b, a]);
        assert_eq!(Policy::Desk.tempo(i), i == 0);
    }
}

#[test]
#[should_panic(expected = "partial frame")]
fn partial_source_is_not_dropped_or_padded() {
    let (mut sample, p, mut source) = fixture();
    sample.samples -= 1;
    source.truncate(sample.samples);
    Mix::Frames.channel(&sample, &source, &p, 0, 29);
}

#[test]
#[should_panic(expected = "insufficient tail")]
fn last_echo_must_fit_even_when_the_direct_path_does() {
    let (mut sample, p, source) = fixture();
    sample.end = sample.samples - 672 - 631 + 1;
    Mix::Skew.channel(&sample, &source, &p, 3, 29);
}

#[test]
#[should_panic(expected = "source range")]
fn invalid_samples_in_the_late_margin_are_not_ignored() {
    let (sample, p, mut source) = fixture();
    source[sample.samples - 1] = f32::NAN;
    Mix::Direct.channel(&sample, &source, &p, 1, 29);
}
