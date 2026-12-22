use super::*;
use crate::{Profile, Sample, Trial, replay_with};
use nexa_audiod::{dsp::frame_rms, traits::AudioError};
use std::collections::BTreeMap;

const F: usize = FRAME_SAMPLES;

struct Vad;
impl VadEngine for Vad {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame_rms(pcm) > 0.004 { 0.9 } else { 0.02 })
    }
}

#[derive(Default)]
struct Wake {
    next: usize,
    at: Option<usize>,
}
impl WakeEngine for Wake {
    fn reset(&mut self) {
        self.next = 0;
    }
    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        let trigger = self.at == Some(self.next) && frame_rms(pcm) >= 0.045;
        self.next += 1;
        Ok(if trigger { 0.9 } else { 0.01 })
    }
}

fn fixture() -> (Plan, Vec<Vec<f32>>) {
    let mut wave = vec![0.; 126 * F];
    wave[30 * F..58 * F].fill(0.0625);
    let mut profiles = BTreeMap::new();
    for name in ["clear", "gain", "impact", "tie"] {
        let mut p = Profile {
            signal: [1000, 470, 270, 150],
            gain: [1000; 4],
            delay: [0, 1, 2, 1],
            wake: [5; 4],
            score: [740; 4],
            hit: None,
            loss: None,
            shared_noise: false,
        };
        match name {
            "gain" => p.gain = [550, 1950, 1100, 1000],
            "impact" => p.hit = Some(1),
            "tie" => {
                p.signal = [1000; 4];
                p.delay = [0; 4];
                p.shared_noise = true;
            }
            _ => {}
        }
        profiles.insert(name.into(), p);
    }
    let samples = vec![Sample {
        id: "tune-0-000-0".into(),
        sha256: String::new(),
        onset: 30 * F,
        end: 58 * F,
        samples: wave.len(),
    }];
    let trials = ["clear", "clear", "gain", "tie", "impact"]
        .into_iter()
        .enumerate()
        .map(|(i, profile)| Trial {
            sample: 0,
            profile: profile.into(),
            rotation: (3 + i) % 4,
            order: if i % 2 == 0 {
                [0, 1, 2, 3]
            } else {
                [3, 2, 1, 0]
            },
            seed: 20261215,
        })
        .collect();
    (
        Plan {
            samples,
            profiles,
            trials,
        },
        vec![wave],
    )
}

fn rows(bytes: &[u8]) -> Vec<Value> {
    assert_eq!(bytes.last(), Some(&b'\n'));
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn bytes(pcm: &[f32]) -> Vec<u8> {
    pcm.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[tokio::test]
async fn the_winning_wire_interval_indexes_all_roles_without_realigning_delays() {
    let (plan, sources) = fixture();
    validate(&plan);
    let (mut traces, mut results) = (vec![], vec![]);
    run(
        &plan,
        &sources,
        Vad,
        Wake {
            at: Some(45),
            ..Wake::default()
        },
        &mut traces,
        &mut results,
    )
    .await;
    let reports = rows(&results);
    assert_eq!(reports.len(), plan.trials.len());
    assert_eq!(reports[0]["hashes"], reports[1]["hashes"]);
    let mut expected = BTreeSet::new();
    for (i, (row, t)) in reports.iter().zip(&plan.trials).enumerate() {
        assert_eq!(row["index"], i);
        let p = &plan.profiles[&t.profile];
        let by_role =
            [0, 1, 2, 3].map(|role| synthesize(&plan.samples[0], &sources[0], p, role, t.seed).pcm);
        let hashes = by_role.each_ref().map(|pcm| super::super::sha(pcm));
        assert_eq!(row["hashes"], json!(hashes));
        expected.extend(hashes);
        let obs = &row["observed"];
        let events = obs["publications"].as_array().unwrap();
        assert_eq!(events.len(), 1);
        let e = &events[0];
        assert_eq!(e.as_object().unwrap().len(), 9);
        let start = e["start"].as_u64().unwrap() as usize;
        let end = start + e["samples"].as_u64().unwrap() as usize;
        let peers = by_role
            .each_ref()
            .map(|pcm| fingerprint(&bytes(&pcm[start..end])));
        let room = ROOMS.iter().position(|&r| e["room"] == r).unwrap();
        let role = (room + 4 - t.rotation) % 4;
        assert_eq!(e["sha256"], peers[role]);
        assert_eq!(e["peers"], json!(peers));
        assert_eq!(e["clipped"], false);
        assert_eq!(e["recovered"], false);
        if t.profile == "tie" {
            assert!(peers.iter().all(|s| s == &peers[0]));
            assert_eq!(e["ambiguous"], true);
        } else {
            assert_eq!(role, usize::from(t.profile == "gain"));
            assert_eq!(e["solo"], true);
            assert_eq!(start, 27 * F);
            assert_eq!(end, (58 + p.delay[role] + 8) * F);
        }
    }
    let records = rows(&traces);
    assert_eq!(records.len(), expected.len());
    for trace in records {
        assert_eq!(trace.as_object().unwrap().len(), 3);
        assert!(expected.remove(trace["pcm_sha256"].as_str().unwrap()));
        for k in ["primary", "vad"] {
            assert_eq!(trace[k].as_array().unwrap().len(), 126);
        }
    }
    assert!(expected.is_empty());
}

#[tokio::test]
async fn no_primary_hit_stays_empty_even_at_the_forced_trigger() {
    let (mut plan, sources) = fixture();
    plan.trials.truncate(1);
    let mut out = vec![];
    run(
        &plan,
        &sources,
        Vad,
        Wake::default(),
        std::io::sink(),
        &mut out,
    )
    .await;
    let output = rows(&out);
    let obs = &output[0]["observed"];
    assert_eq!(obs["publications"], json!([]));
    for room in ROOMS {
        assert_eq!(obs["counts"][room]["detected"], 0);
    }
}

#[tokio::test]
async fn historical_primary_keeps_the_same_counters_and_election_fields() {
    let (plan, sources) = fixture();
    let t = &plan.trials[0];
    let p = &plan.profiles[&t.profile];
    let mut cache = Cache::new(
        Vad,
        Wake {
            at: Some(45),
            ..Wake::default()
        },
        None,
        std::io::sink(),
    );
    let inputs = [0, 1, 2, 3].map(|role| {
        let mut input = synthesize(&plan.samples[0], &sources[0], p, role, t.seed);
        let mut feed = cache.resolve(input.pcm.clone());
        feed.arm = Arm::Primary;
        input.feed = Some(feed);
        input
    });
    let old = replay_with(t, p, inputs.clone(), WakeArbiter::default(), |_| {}).await;
    let streams = Streams {
        by_role: inputs.each_ref().map(|x| x.pcm.clone()),
        rotation: t.rotation,
    };
    let mut new =
        replay_observed(t, p, inputs, WakeArbiter::default(), |_| {}, Some(&streams)).await;
    assert_eq!(old["publications"][0].as_object().unwrap().len(), 4);
    let e = new["publications"][0].as_object_mut().unwrap();
    for field in ["clipped", "samples", "start", "sha256", "peers"] {
        assert!(e.remove(field).is_some());
    }
    assert_eq!(old, new);
}

#[test]
fn retain_the_final_half_frame_and_match_bits_even_for_zero() {
    let mut pcm = vec![0.; F + 112_000];
    pcm[F] = -0.;
    let clip = bytes(&pcm[F..]);
    assert_eq!(locate(&pcm, &clip), Some(F));
    assert_eq!(locate(&pcm, &clip[..4 * 112_000 - 1]), None);
    assert_eq!(locate(&pcm, &clip[..4 * 112_000 - 4]), None);
    assert_eq!(locate(&pcm, &[]), None);
    assert_eq!(locate(&pcm, &bytes(&pcm)), None);
    pcm[F] = 0.;
    assert_eq!(locate(&pcm, &clip), None);
    pcm[F + 1] = -0.;
    pcm.push(0.);
    assert_eq!(locate(&pcm, &clip), None);
    assert_eq!(locate(&[0.; F + 1], &bytes(&[0.; F])), None);
}

#[test]
fn reject_invalid_geometry_or_loss_before_model_work() {
    let invalid: [fn(&mut Plan); 7] = [
        |p| p.trials[0].order = [0, 1, 2, 2],
        |p| p.trials[0].rotation = 4,
        |p| p.trials[0].sample = 1,
        |p| p.trials[0].profile = "other".into(),
        |p| p.profiles.get_mut("clear").unwrap().loss = Some(0),
        |p| p.profiles.get_mut("clear").unwrap().delay[0] = 1,
        |p| p.trials.clear(),
    ];
    for mutate in invalid {
        let (mut plan, _) = fixture();
        mutate(&mut plan);
        assert!(std::panic::catch_unwind(|| validate(&plan)).is_err());
    }
}

#[test]
fn a_clipped_publication_must_match_its_rotated_room_even_at_the_cap() {
    let streams = Streams {
        by_role: [0.0625, 0.125, 0.25, 0.5].map(|level| {
            let mut waveform = vec![0.; 89 * F];
            waveform[F] = level;
            waveform[F + 111_999] = -level;
            waveform.into()
        }),
        rotation: 3,
    };
    let mut u = AudioUtterance {
        sample_rate: 16_000,
        room_id: ROOMS[0].into(),
        pcm_f32le: bytes(&streams.by_role[1][F..F + 112_000]),
        leading_speech_cut: true,
        ..Default::default()
    };
    let mut row = json!({});
    streams.annotate(&u, &mut row);
    assert_eq!(row["clipped"], true);
    assert_eq!(row["start"], F);
    assert_eq!(row["samples"], 112_000);
    assert_eq!(row["peers"][1], row["sha256"]);
    for role in 0..4 {
        let clip = &streams.by_role[role][F..F + 112_000];
        assert_eq!(row["peers"][role], fingerprint(&bytes(clip)));
    }
    u.room_id = ROOMS[1].into();
    assert!(std::panic::catch_unwind(|| streams.annotate(&u, &mut json!({}))).is_err());
}

#[tokio::test]
async fn a_primary_hit_cannot_substitute_proxy_labels_for_silero() {
    struct Quiet;
    impl VadEngine for Quiet {
        fn speech_probability(&mut self, _: &[f32]) -> Result<f32, AudioError> {
            Ok(0.01)
        }
    }
    let (mut plan, sources) = fixture();
    plan.trials.truncate(1);
    let mut out = vec![];
    run(
        &plan,
        &sources,
        Quiet,
        Wake {
            at: Some(45),
            ..Wake::default()
        },
        std::io::sink(),
        &mut out,
    )
    .await;
    let output = rows(&out);
    let obs = &output[0]["observed"];
    let room = ROOMS[plan.trials[0].rotation];
    assert!(obs["signals"][room]["voice_frames"].as_u64().unwrap() > 0);
    assert_eq!(obs["counts"][room]["detected"], 1);
    assert_eq!(obs["counts"][room]["no_speech"], 1);
    assert_eq!(obs["publications"], json!([]));
}

#[test]
fn validate_full_plan_limits_and_unique_source_ids_without_running_trials() {
    let (mut plan, _) = fixture();
    let sample = |index| Sample {
        id: format!("tune-0-{index:03}-0"),
        sha256: String::new(),
        onset: 30 * F,
        end: 58 * F,
        samples: 126 * F,
    };
    let trial = || Trial {
        sample: 0,
        profile: "clear".into(),
        rotation: 0,
        order: [0, 1, 2, 3],
        seed: 20261215,
    };
    plan.trials.resize_with(1800, trial);
    plan.samples.extend((1..192).map(sample));
    validate(&plan);
    plan.samples.push(sample(192));
    assert!(std::panic::catch_unwind(|| validate(&plan)).is_err());
    plan.samples.pop();
    plan.trials.push(trial());
    assert!(std::panic::catch_unwind(|| validate(&plan)).is_err());
    plan.trials.pop();
    plan.samples[191] = sample(0);
    assert!(std::panic::catch_unwind(|| validate(&plan)).is_err());
}

#[cfg(feature = "voice-lab")]
mod admission_contract {
    use super::*;

    // Independent cold runs. Removing exactly one receipt per actual
    // publication must recover every AR226 field, including the peer hashes.
    async fn compare(plan: &Plan, sources: &[Vec<f32>], at: Option<usize>) -> Vec<Value> {
        validate(plan);
        let wake = || Wake {
            at,
            ..Wake::default()
        };
        let (mut traces, mut original) = (vec![], vec![]);
        run(plan, sources, Vad, wake(), &mut traces, &mut original).await;
        let (mut again, mut enriched) = (vec![], vec![]);
        let arbiters = std::cell::Cell::new(0);
        run_with(
            plan,
            sources,
            (Vad, wake()),
            &mut again,
            &mut enriched,
            admission::WithReceipt,
            || {
                arbiters.set(arbiters.get() + 1);
                WakeArbiter::default()
            },
        )
        .await;
        assert_eq!(arbiters.get(), plan.trials.len());
        assert!(traces == again);
        let mut measured = rows(&enriched);
        let mut receipts = vec![];
        for row in &mut measured {
            for event in row["observed"]["publications"].as_array_mut().unwrap() {
                let r = event.as_object_mut().unwrap().remove("receipt").unwrap();
                assert_eq!(r.as_object().unwrap().len(), 4);
                assert_eq!(r["kind"], 1);
                assert_eq!(
                    (r["score"].as_f64().unwrap() as f32).to_bits(),
                    0.9_f32.to_bits()
                );
                assert!((0.0..=1.0).contains(&r["rms"].as_f64().unwrap()));
                receipts.push(r);
            }
        }
        assert_eq!(measured, rows(&original));
        receipts
    }

    #[tokio::test]
    async fn only_winners_receive_a_receipt_across_profiles_and_orders() {
        let (mut plan, sources) = fixture();
        let receipts = compare(&plan, &sources, Some(45)).await;
        assert_eq!(receipts.len(), plan.trials.len());
        assert!(receipts.iter().all(|r| r["command_tail"] == "quiet"));
        // The first clear winner publishes [27, 66), but its decision RMS
        // starts at W-15 (30), independently of the extra prefix.
        let clear = synthesize(
            &plan.samples[0],
            &sources[0],
            &plan.profiles["clear"],
            0,
            plan.trials[0].seed,
        );
        let expected = frame_rms(&clear.pcm[30 * F..66 * F]);
        assert_ne!(
            expected.to_bits(),
            frame_rms(&clear.pcm[27 * F..66 * F]).to_bits()
        );
        assert_eq!(
            (receipts[0]["rms"].as_f64().unwrap() as f32).to_bits(),
            expected.to_bits()
        );
        plan.trials.truncate(1);
        assert!(compare(&plan, &sources, None).await.is_empty());
    }

    #[tokio::test]
    async fn tail_uses_only_the_original_winners_following_frames() {
        let (mut plan, mut sources) = fixture();
        plan.trials.truncate(1);
        // The clear winner ends at frame 66 (exclusive). Two later votes
        // veto. One vote at the end of the 24-frame window is inconclusive.
        for (span, tail) in [(72..74, "continued"), (89..90, "unknown")] {
            let mut with_votes = sources.clone();
            with_votes[0][span.start * F..span.end * F].fill(0.0625);
            let receipts = compare(&plan, &with_votes, Some(45)).await;
            assert_eq!(receipts.len(), 1);
            assert_eq!(receipts[0]["command_tail"], tail);
        }

        // A late trigger closes at 123 with only three observations left.
        // The one-scalar input fence cannot complete its pending window.
        sources[0][94 * F..115 * F].fill(0.0625);
        let pending = compare(&plan, &sources, Some(103)).await;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0]["command_tail"], "unknown");
    }
}
