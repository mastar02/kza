use super::*;
use crate::measured::sha;
use nexa_audiod::{dsp::frame_rms, traits::AudioError};

const F: usize = FRAME_SAMPLES;

fn grid() -> Vec<u8> {
    let gain = json!({
        "signal":[1000,470,270,150], "gain":[550,1950,1100,1000], "delay":[0,1,2,1],
        "wake":([5;4]), "score":([740;4]), "loss":null,"hit":null,"shared_noise":false
    });
    let names = ["gain", "equal", "opposite", "echo", "skew"];
    let profiles = names
        .map(|name| (name, gain.clone()))
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut samples = Vec::new();
    let mut trials = Vec::new();
    for voice in 0..2 {
        for script in 0..35 {
            for variant in 0..4 {
                let id = format!("holdout-{voice}-{script:03}-{variant}");
                let slot = samples.len();
                samples.push(json!({"id":id, "sha256":fingerprint(id.as_bytes()),
                    "onset":30*F,"end":58*F,"samples":if slot == 0 {126*F} else {186_880}}));
                let mut order = [0, 1, 2, 3];
                order.sort_by_cached_key(|role| fixed(&format!("{id}/{role}")));
                let seed = fixed(&id);
                for profile in names {
                    for rotation in 0..4 {
                        for _ in 0..2 {
                            trials
                                .push(json!({"sample":slot,"profile":profile,"rotation":rotation,
                                "order":order, "seed":seed}));
                            order.reverse();
                        }
                    }
                }
            }
        }
    }
    serde_json::to_vec(&json!({"profiles":profiles,"samples":samples,"trials":trials})).unwrap()
}

fn rejects(plan: &Plan) {
    assert!(std::panic::catch_unwind(|| validate(plan)).is_err());
}

#[test]
fn the_holdout_calendar_is_complete_and_uses_roles_before_rotating() {
    let mut plan = read_plan(grid().as_slice());
    assert_eq!(plan.samples.len(), 280);
    assert_eq!(plan.trials.len(), 11_200);
    assert_eq!(plan.trials[0].order, [3, 0, 1, 2]);
    assert_eq!(plan.trials[7].order, [2, 1, 0, 3]);
    assert_eq!(plan.trials[0].seed, 2_894_064_603);
    assert_eq!(plan.samples[279].id, "holdout-1-034-3");
    assert!(std::panic::catch_unwind(|| super::super::validate(&plan)).is_err());

    for (a, b) in [(0, 1), (2, 4), (4, 12), (10, 50)] {
        plan.trials.swap(a, b);
        rejects(&plan);
        plan.trials.swap(a, b);
    }
    plan.trials[0].seed ^= 1;
    rejects(&plan);
    plan.trials[0].seed ^= 1;
    plan.trials[0].order = [3, 0, 1, 1];
    rejects(&plan);
    plan.trials[0].order = [3, 0, 1, 2];
    let last = plan.trials.pop().unwrap();
    rejects(&plan);
    plan.trials.push(last);

    plan.samples.swap(0, 1);
    rejects(&plan);
    plan.samples.swap(0, 1);
    for id in ["tune-0-000-0", "../holdout-0-000-0", "holdout-0-000-1"] {
        plan.samples[0].id = id.to_owned();
        rejects(&plan);
    }
    plan.samples[0].id = "holdout-0-000-0".into();
    for length in [0, 123 * F, 124 * F - 1, 126 * F + 1, 147 * F] {
        plan.samples[0].samples = length;
        rejects(&plan);
    }
    plan.samples[0].samples = 124 * F;
    validate(&plan);
    plan.samples[0].end += 1;
    rejects(&plan);
    plan.samples[0].end -= 1;
    plan.samples[0].sha256.replace_range(..1, "g");
    rejects(&plan);
    plan.samples[0].sha256.replace_range(..1, "0");
    for mode in MODES {
        plan.profiles.get_mut(mode).unwrap().gain.swap(0, 1);
        rejects(&plan);
        plan.profiles.get_mut(mode).unwrap().gain.swap(0, 1);
    }
    validate(&plan);
    plan.profiles.remove("echo");
    rejects(&plan);
}

#[test]
fn all_twenty_signals_match_the_independent_pr7_pr8_numpy_oracles() {
    let plan = read_plan(grid().as_slice());
    let sample = &plan.samples[0];
    let mut source = vec![0.; sample.samples];
    for (i, x) in source[sample.onset..sample.end].iter_mut().enumerate() {
        *x = ((i * 67 % 6145) as f32 - 3072.) / 32768.;
    }
    // SHA256 of four concatenated lowercase hex digests (role order).
    // array_noise.channels: gain / flat / swap, then array_arrival_signals.channels.
    let expected = [
        "5bc2e6959b223b8a96c3b48df72486b7397a0b967d30fe13ca9eebaca8122bc9",
        "0de18c3c395d637378e2ad2d614b8518d2a1aa4fdb565a57a2e66412822de5c9",
        "d209fdb7f0603dd0a897f2c71b8394908d7bbf00b7789b88e22bba8babdc5ec9",
        "19714e3eab9f1fd4bc07d4f55829ed7172d53eda430b0918b16b0bf3749e02df",
        "dec50b3b22fc573389cea379fa413f0ebdc601b08dda98228cd9aa7ba8ef4605",
    ];
    let p = &plan.profiles["gain"];
    for (t, pin) in plan.trials.iter().step_by(8).zip(expected) {
        let hashes = [0, 1, 2, 3].map(|role| {
            let original = synthesize(sample, &source, p, role, t.seed);
            let x = mix(sample, &source, p, t, role);
            assert_eq!(x.trigger, original.trigger);
            assert_eq!(x.voiced, original.voiced);
            assert_eq!(x.pcm.len(), source.len());
            sha(&x.pcm)
        });
        assert_eq!(fingerprint(hashes.concat().as_bytes()), pin);
    }
}

#[derive(Default)]
struct Engines(usize);
impl VadEngine for Engines {
    fn speech_probability(&mut self, data: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame_rms(data) > 0.004 { 0.95 } else { 0.02 })
    }
}
impl WakeEngine for Engines {
    fn reset(&mut self) {
        self.0 = 0;
    }
    fn wake_score(&mut self, data: &[f32]) -> Result<f32, AudioError> {
        let n = self.0;
        self.0 += 1;
        Ok(match n {
            45 | 46 if frame_rms(data) >= 0.045 => {
                if n == 45 {
                    0.4
                } else {
                    0.95
                }
            }
            _ => 0.01,
        })
    }
}

fn rows(bytes: &[u8]) -> Vec<Value> {
    assert_eq!(bytes.last(), Some(&b'\n'));
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

#[tokio::test]
async fn one_primary_crossing_keeps_its_interval_and_first_score_across_eight_replays() {
    let mut plan = read_plan(grid().as_slice());
    // Only the first complete block for this CPU-only integration test.
    plan.samples.truncate(1);
    plan.trials.truncate(8);
    let mut wave = vec![0.; 126 * F];
    wave[30 * F..58 * F].fill(0.0625);
    #[cfg(feature = "voice-lab")]
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let (mut traces, mut results) = (vec![], vec![]);
    let sources = [wave];
    run(
        &plan,
        &sources,
        Engines::default(),
        Engines::default(),
        &mut traces,
        &mut results,
    )
    .await;
    let (mut again, mut replayed) = (vec![], vec![]);
    let arbiters = std::cell::Cell::new(0);
    run_with(
        &plan,
        &sources,
        Engines::default(),
        Engines::default(),
        &mut again,
        &mut replayed,
        || {
            arbiters.set(arbiters.get() + 1);
            WakeArbiter::default()
        },
    )
    .await;
    assert_eq!(arbiters.get(), 8);
    assert!(traces == again && results == replayed);
    let traces = rows(&traces);
    let results = rows(&results);
    assert_eq!(traces.len(), 4);
    assert_eq!(results.len(), 8);
    for tr in &traces {
        assert_eq!(tr.as_object().unwrap().len(), 3);
        for k in ["primary", "vad"] {
            assert_eq!(tr[k].as_array().unwrap().len(), 126);
        }
    }
    assert_eq!(traces[1]["primary"][45], 0.4f32.to_bits());
    assert_eq!(traces[1]["primary"][46], 0.95f32.to_bits());
    for (i, row) in results.iter().enumerate() {
        assert_eq!(row["index"], i);
        for (role, tr) in traces.iter().enumerate() {
            assert_eq!(row["hashes"][role], tr["pcm_sha256"]);
        }
        let winner = ROOMS[(i / 2 + 1) % 4];
        let obs = &row["observed"];
        assert_eq!(obs["signals"][winner]["trigger"], 36);
        assert_eq!(obs["counts"][winner]["detected"], 1);
        let events = obs["publications"].as_array().unwrap();
        assert_eq!(events.len(), 1);
        let e = &events[0];
        assert_eq!(e.as_object().unwrap().len(), 9);
        assert_eq!(e["room"], winner);
        assert_eq!(e["start"], 27 * F);
        assert_eq!(e["samples"], 40 * F);
        assert_eq!(e["sha256"], e["peers"][1]);
        assert_eq!(
            e["peers"],
            results[0]["observed"]["publications"][0]["peers"]
        );
    }
}

#[test]
fn profile_labels_must_be_unique_even_when_all_values_are_identical() {
    let shape = grid();
    let model: Value = serde_json::from_slice(&shape).unwrap();
    let gain = &model["profiles"]["gain"];
    let raw = std::str::from_utf8(&shape).unwrap();
    let named = model["profiles"].to_string();
    let duplicate = format!(r#"{{"gain":{gain},{}"#, &named[1..]);
    let positional = json!([gain, gain, gain, gain, gain]).to_string();
    for replacement in [duplicate, positional] {
        let invalid = raw.replacen(&named, &replacement, 1);
        assert_ne!(invalid, raw);
        assert!(std::panic::catch_unwind(|| read_plan(invalid.as_bytes())).is_err());
    }
}

#[test]
fn the_first_crossing_must_belong_to_the_delivered_interval_and_role() {
    let streams = Streams {
        by_role: [1, 2, 3, 4].map(|tag| {
            let mut pcm = vec![0.; 3 * F];
            pcm[F] = tag as f32 / 8.;
            pcm.into()
        }),
        rotation: 1,
    };
    let u = AudioUtterance {
        room_id: ROOMS[3].into(),
        sample_rate: 16_000,
        wake_score: 0.40,
        pcm_f32le: streams.by_role[2][F..2 * F]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        ..Default::default()
    };
    let mut observer = Checked {
        streams,
        first: [None; 4],
    };
    observer.first[2] = Some((1, 0.40));
    let check = |o: &Checked, n| o.publication(&u, &mut json!({}), n);
    check(&observer, 1);
    assert!(std::panic::catch_unwind(|| check(&observer, 0)).is_err());
    for invalid in [
        Some((0, 0.40)),
        Some((2, 0.40)),
        Some((1, 0.4_f32.next_up())),
        None,
    ] {
        observer.first[2] = invalid;
        assert!(std::panic::catch_unwind(|| check(&observer, 1)).is_err());
    }
}

// AR240. Use the registered mixer and order with an invented 112-frame
// pulse and head scores. No model, WAV or observed trace is loaded.
#[cfg(feature = "voice-lab")]
#[tokio::test]
async fn a_loud_preroll_can_reverse_the_recording_or_leave_four_yields() {
    use crate::measured::{Feed, Trace};

    const W: usize = 42;
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let mut plan = read_plan(grid().as_slice());
    let mut wave = vec![0.; 112 * F];
    wave[30 * F..38 * F].fill(0.3125);
    wave[38 * F..45 * F].fill(0.015625);

    for (profile, winners) in [("echo", [Some(2), Some(1)]), ("skew", [Some(0), None])] {
        let skew = profile == "skew";
        let p = &plan.profiles[profile];
        let trials: Vec<_> = plan
            .trials
            .iter()
            .filter(|t| t.seed == 3_224_287_928 && t.profile == profile)
            .collect();
        assert_eq!(trials.len(), 8);
        let sample = &mut plan.samples[trials[0].sample];
        sample.samples = wave.len();
        sample.end = 45 * F;
        let first = [0, 1, 2, 3].map(|i| (skew || i != 3).then_some((W, 0.8 - i as f32 * 0.05)));
        let views = [0, 1, 2, 3].map(|role| {
            let mut input = mix(sample, &wave, p, trials[0], role);
            let mut vad = vec![0.02; 112];
            // Pre-roll evidence for all, a sustained voiced triple only on skew 0.
            vad[30..45].fill(0.4);
            vad[W + 1] = 0.95;
            if skew && role == 0 {
                vad[W..W + 3].fill(0.95);
            }
            let mut primary = vec![0.; 112];
            if let Some((n, score)) = first[role] {
                primary[n] = score;
            }
            input.feed = Some(Feed {
                arm: Arm::Primary,
                pcm: input.pcm.clone(),
                trace: Arc::new(Trace {
                    hash: sha(&input.pcm),
                    vad,
                    primary,
                    probe: vec![],
                }),
            });
            input
        });
        // Compute the closing RMS directly from each waveform, including the
        // 15 pre-trigger frames that are absent from the live peak.
        let closing = views
            .each_ref()
            .map(|v| frame_rms(&v.pcm[(W - 15) * F..(W + 14) * F]).to_bits());
        for t in trials {
            let winner = match t.order {
                [3, 2, 0, 1] => winners[0],
                [1, 0, 2, 3] => winners[1],
                _ => panic!("unexpected test order"),
            };
            let streams = Streams {
                by_role: views.each_ref().map(|v| v.pcm.clone()),
                rotation: t.rotation,
            };
            let arb = WakeArbiter::synthetic_rank_witness();
            let observer = Checked { streams, first };
            let replay = replay_observed(
                t,
                p,
                views.clone(),
                arb.clone(),
                |n| arb.synthetic_frame(n),
                Some(&observer),
            );
            let row = tokio::time::timeout(Duration::from_secs(15), replay)
                .await
                .unwrap();
            let room = |i: usize| ROOMS[(i + t.rotation) % 4];
            let clips = row["publications"].as_array().unwrap();
            assert_eq!(clips.len(), usize::from(winner.is_some()));
            if let Some(i) = winner {
                assert_eq!(clips[0]["room"], room(i));
                assert_eq!(clips[0]["ambiguous"], true);
                assert_eq!(clips[0]["start"], (W - 15) * F);
                assert_eq!(clips[0]["samples"], 29 * F);
            }
            for (i, hit) in first.iter().enumerate() {
                let c = &row["counts"][room(i)];
                assert_eq!(c["detected"], usize::from(hit.is_some()));
                assert_eq!(c["selected"], usize::from(winner == Some(i)));
                assert_eq!(
                    c["yielded"],
                    usize::from(hit.is_some() && winner != Some(i))
                );
                assert_eq!(c["dropped"], 0);
            }

            // Each snapshot precedes max(live_peak, closing_rms).
            let audit = arb.synthetic_rank_events();
            let mut finishes = audit.iter().filter(|e| e["event"] == "finish");
            for role in t.order.into_iter().filter(|&i| first[i].is_some()) {
                let e = finishes.next().unwrap();
                assert_eq!(e["frame"], W + 13);
                assert_eq!(e["reserve"], false);
                let active = e["active"].as_array().unwrap();
                let own = active.iter().find(|c| c["id"] == e["id"]).unwrap();
                assert_eq!(own["room"], room(role));
                assert_eq!(own["voice"].as_u64().unwrap() > 0, skew && role == 0);
                assert_eq!(e["closing"], closing[role]);
                if winner.is_none() && role >= 2 {
                    // Both remaining claims still face the sustained voice
                    // of 0 even though it yielded. Nobody has won.
                    assert!(active.iter().all(|c| c["won"] == false));
                    assert!(own["prior_voice"].as_u64().unwrap() > 0);
                }
                if !skew && winner == Some(role) {
                    // Peak ranking with no sustained voice. First finisher
                    // outranks every live rival without any score tie.
                    assert!(
                        active
                            .iter()
                            .all(|c| c["peak"].as_u64().unwrap() < u64::from(closing[role]))
                    );
                }
                if skew && role == 0 {
                    // Only the closing level of 1 exceeds the closing level
                    // of 0. Yielding first leaves that higher value as a veto.
                    let peak = own["peak"].as_u64().unwrap().max(u64::from(closing[0]));
                    if winner.is_none() {
                        assert_eq!(own["veto"], closing[1]);
                        assert!(u64::from(closing[1]) > peak);
                    } else {
                        let live = active.iter().find(|c| c["room"] == room(1)).unwrap();
                        assert!(live["peak"].as_u64().unwrap() < peak);
                        assert!(own["veto"].as_u64().unwrap() < peak);
                    }
                }
            }
            assert!(finishes.next().is_none());
        }
    }
}

#[cfg(feature = "voice-lab")]
#[path = "probe.rs"]
mod probe;
