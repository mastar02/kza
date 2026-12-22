//! AR231-N. Only the synthetic holdout. Reuse AR226's primary replay,
//! including its full-frame fence, quiet context and post-election digests.
use super::*;
use crate::Sample;
use serde::Deserialize;
use std::io::Read;

const MODES: [&str; 5] = ["gain", "equal", "opposite", "echo", "skew"];
const SAMPLES: usize = 2 * 35 * 4;
const RUNS: usize = 4 * 2;

fn fixed(key: &str) -> u32 {
    let hash = ring::digest::digest(&SHA256, format!("20261215/{key}").as_bytes());
    u32::from_le_bytes(hash.as_ref()[..4].try_into().unwrap())
}

// Deserialize only maps and reject duplicate profile names. An array in
// declaration order would otherwise deserialize as a struct without names.
fn profiles<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<std::collections::BTreeMap<String, Profile>, D::Error> {
    struct Unique;
    impl<'de> serde::de::Visitor<'de> for Unique {
        type Value = std::collections::BTreeMap<String, Profile>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("five unique reserve profiles")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut profiles = Self::Value::new();
            while let Some((key, value)) = map.next_entry::<String, Profile>()? {
                if !MODES.contains(&key.as_str()) || profiles.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("invalid reserve profile"));
                }
            }
            Ok(profiles)
        }
    }
    d.deserialize_map(Unique)
}

// Neither a tune alias nor an alternate file name can reach Sample::load_wave.
pub(crate) fn read_plan(reader: impl Read) -> Plan {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        samples: Vec<Sample>,
        #[serde(deserialize_with = "profiles")]
        profiles: std::collections::BTreeMap<String, Profile>,
        trials: Vec<Trial>,
    }
    let wire: Wire = serde_json::from_reader(reader).unwrap();
    let plan = Plan {
        samples: wire.samples,
        profiles: wire.profiles,
        trials: wire.trials,
    };
    validate(&plan);
    plan
}

fn validate(plan: &Plan) {
    assert_eq!(plan.samples.len(), SAMPLES);
    assert_eq!(plan.trials.len(), SAMPLES * MODES.len() * RUNS);
    assert_eq!(plan.profiles.len(), MODES.len());
    for name in MODES {
        validate_profile("gain", &plan.profiles[name]);
    }
    let mut trials = plan.trials.iter();
    for (i, s) in plan.samples.iter().enumerate() {
        let id = format!("holdout-{}-{:03}-{}", i / 140, i / 4 % 35, i % 4);
        assert_eq!(s.id, id);
        assert!(s.samples <= 186_880 && s.samples.is_multiple_of(FRAME_SAMPLES));
        assert!(s.onset >= 16 * FRAME_SAMPLES && s.onset < s.end);
        assert!(s.end <= s.samples.saturating_sub(66 * FRAME_SAMPLES));
        assert!(s.sha256.len() == 64 && s.sha256.as_bytes().iter().all(u8::is_ascii_hexdigit));
        let seed = fixed(&id);
        let mut forward = [0, 1, 2, 3];
        forward.sort_by_key(|r| fixed(&format!("{id}/{r}")));
        let mut reverse = forward;
        reverse.reverse();
        for mode in MODES {
            for rotation in 0..4 {
                for order in [forward, reverse] {
                    let t = trials.next().unwrap();
                    assert_eq!(
                        (t.sample, t.profile.as_str(), t.rotation, t.order, t.seed),
                        (i, mode, rotation, order, seed)
                    );
                }
            }
        }
    }
    assert!(trials.next().is_none());
}

// Keep the scripted onset and speech mask identical to gain. They only
// label the published aggregates. Both clocks consume the measured trace.
fn mix(s: &Sample, source: &[f32], p: &Profile, t: &Trial, role: usize) -> Input {
    assert_eq!(source.len(), s.samples);
    let mut input = synthesize(s, source, p, role, t.seed);
    let gain = f32::from(p.gain[role]) / 1000.;
    let factor = f32::from(p.signal[role]) / 1000.;
    let (delay, noise, echo) = match t.profile.as_str() {
        "gain" => return input,
        "equal" => (p.delay[role] * FRAME_SAMPLES, 0.002 / gain, false),
        "opposite" => {
            let swapped = f32::from(p.gain[[1, 0, 2, 3][role]]) / 1000.;
            (p.delay[role] * FRAME_SAMPLES, 0.002 * swapped / gain, false)
        }
        "echo" => ([0, 112, 272, 432][role], 0.002, true),
        "skew" => ([224, 112, 352, 672][role], 0.002, true),
        _ => unreachable!(),
    };
    let early = [113, 163, 229, 281][role];
    let late = [347, 461, 557, 631][role];
    let lag = delay + if echo { late } else { 0 };
    assert!(s.end <= source.len().saturating_sub(lag));
    // PR7 / PR8 noise signs belong to the receiving sample, not its
    // delayed source. Preserve f32 operation order and reject clipping.
    let signs = synthesize(s, &vec![0.; source.len()], p, role, t.seed);
    for (n, y) in Arc::make_mut(&mut input.pcm).iter_mut().enumerate() {
        let at = |k| n.checked_sub(delay + k).map_or(0., |j| source[j]);
        let voice = if echo {
            (0.75 * at(0) + 0.1875 * at(early)) - 0.0625 * at(late)
        } else {
            at(0)
        };
        *y = gain * (factor * voice + noise.copysign(signs.pcm[n]));
        assert!((-1.0..=1.).contains(y), "clipped mixture");
    }
    input
}

struct Checked {
    streams: Streams,
    first: [Option<(usize, f32)>; 4],
}

impl Observer for Checked {
    fn publication(&self, u: &AudioUtterance, event: &mut Value, detected: u64) {
        self.streams.annotate(u, event);
        assert!(detected > 0);
        if detected == 1 {
            // Fresh pipelines, no playback and no other head: the first
            // crossing starts this room's sole claim. A later claim would
            // need a separate trace association and is never inferred here.
            let room = ROOMS.iter().position(|&r| r == u.room_id).unwrap();
            let role = (room + 4 - self.streams.rotation) % 4;
            let (frame, score) = self.first[role].unwrap();
            assert_eq!(score.to_bits(), u.wake_score.to_bits(), "wake score drift");
            let start = event["start"].as_u64().unwrap() as usize;
            assert!(start <= frame * FRAME_SAMPLES);
            assert!((frame + 1) * FRAME_SAMPLES <= start + u.pcm_f32le.len() / 4);
        }
    }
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
        vad,
        wake,
        traces,
        results,
        WakeArbiter::default,
    )
    .await;
}

pub(crate) async fn run_with(
    plan: &Plan,
    sources: &[Vec<f32>],
    vad: impl VadEngine,
    wake: impl WakeEngine,
    traces: impl Write,
    mut results: impl Write,
    new_arbiter: impl Fn() -> WakeArbiter,
) {
    let mut cache = Cache::new(vad, wake, None, traces);
    assert_eq!(sources.len(), plan.samples.len());
    // Each block shares only immutable role PCM and the offline model
    // outputs. Every replay creates four new cursors and a fresh arbiter.
    let (groups, rest) = plan.trials.as_chunks::<RUNS>();
    assert!(rest.is_empty());
    for (block, group) in groups.iter().enumerate() {
        let t = &group[0];
        let p = &plan.profiles[&t.profile];
        let inputs = [0, 1, 2, 3].map(|role| {
            let mut input = mix(&plan.samples[t.sample], &sources[t.sample], p, t, role);
            let mut feed = cache.resolve(input.pcm.clone());
            feed.arm = Arm::Primary;
            input.feed = Some(feed);
            input
        });
        let first = inputs.each_ref().map(|input| {
            input
                .feed
                .as_ref()
                .unwrap()
                .trace
                .primary
                .iter()
                .copied()
                .enumerate()
                .find(|&(_, score)| score >= 0.40)
        });
        for (offset, trial) in group.iter().enumerate() {
            let streams = Streams {
                by_role: inputs.each_ref().map(|v| v.pcm.clone()),
                rotation: trial.rotation,
            };
            let observer = Checked { streams, first };
            emit(
                block * RUNS + offset,
                trial,
                p,
                inputs.clone(),
                &new_arbiter,
                &observer,
                &mut results,
            )
            .await;
        }
    }
    cache.flush();
    results.flush().unwrap();
}

#[cfg(test)]
#[path = "reserve/tests.rs"]
mod tests;
