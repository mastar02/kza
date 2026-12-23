use super::*;

fn key() -> Key {
    Key {
        format: FORMAT.into(),
        manifest: "tune".into(),
        adapter: ["session".into(), "oww".into(), "bank".into()],
        ort: "runtime".into(),
        arch: "cpu".into(),
        rate: SAMPLE_RATE,
        frame: FRAME_SAMPLES,
        vad: "silero".into(),
        primary: ["base".into(), "mel".into(), "embedding".into()],
        bank: true,
        probe: Some(["p12".into(), "mel".into(), "embedding".into()]),
    }
}

fn pcm() -> Arc<[f32]> {
    let mut audio = vec![0.125; 2 * FRAME_SAMPLES];
    audio[FRAME_SAMPLES] = -0.25;
    Arc::from(audio)
}

fn signal(audio: &[f32]) -> Signal {
    Signal::new("test-a".into(), "synthetic".into(), audio)
}

fn recording() -> Cursor {
    let audio = pcm();
    let cursor = Cursor::begin(signal(&audio), audio, None, &key());
    cursor.reset_vad();
    cursor.reset_wake();
    cursor
}

fn output(i: usize) -> RawWake {
    RawWake {
        primary: if i == 0 {
            0.40
        } else {
            f32::from_bits(0.40_f32.to_bits() - 1)
        },
        bank: Some(0.65),
        probe: Some(if i == 0 { 0.90 } else { 0.60 }),
        native_ms: 1.25,
    }
}

fn recorded() -> Bank {
    let cursor = recording();
    for (i, samples) in pcm().as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        cursor.vad(samples, || Ok(0.47)).unwrap();
        cursor.wake(samples, || Ok(output(i))).unwrap();
    }
    let (wave, _, _) = cursor.finish();
    Bank {
        key: key(),
        waves: VecDeque::from([wave]),
    }
}

#[test]
fn exact_round_trip_skips_both_engines_and_applies_policy_only_after_replay() {
    let bytes = Archive::encode(recorded());
    assert_eq!(bytes, Archive::encode(recorded()));
    for (bank, probe) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut request = key();
        request.bank = bank;
        if !probe {
            request.probe = None;
        }
        let mut data = Archive::decode(&bytes, &request, 1);
        let audio = pcm();
        let cursor = Cursor::begin(
            signal(&audio),
            audio.clone(),
            data.waves.pop_front(),
            &request,
        );
        cursor.reset_vad();
        cursor.reset_wake();
        for (i, samples) in audio.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
            let vad = cursor
                .vad(samples, || panic!("unexpected native VAD"))
                .unwrap();
            let raw = cursor
                .wake(samples, || panic!("unexpected native wake"))
                .unwrap();
            assert_eq!(vad.to_bits(), 0.47_f32.to_bits());
            assert_eq!(raw.primary.to_bits(), output(i).primary.to_bits());
            assert_eq!(raw.native_ms, output(i).native_ms);
            assert_eq!(raw.bank, output(i).bank.filter(|_| bank));
            assert_eq!(raw.probe, output(i).probe.filter(|_| probe));
            if !probe {
                assert_eq!(raw.additional(None).unwrap(), raw.bank);
            } else if i == 0 {
                assert_eq!(raw.additional(Some(0.9)).unwrap(), Some(0.9));
                assert_eq!(
                    raw.additional(Some(0.95)).unwrap(),
                    Some(if bank { 0.65 } else { 0.0 })
                );
            } else {
                assert_eq!(
                    raw.additional(Some(0.55)).unwrap(),
                    Some(if bank { 0.65 } else { 0.60 })
                );
            }
        }
        cursor.finish();
        assert!(data.waves.is_empty());
    }
}

#[test]
fn every_changed_inference_input_invalidates_the_key() {
    let bytes = Archive::encode(recorded());
    let rejects = |request: Key| {
        assert!(std::panic::catch_unwind(|| Archive::decode(&bytes, &request, 1)).is_err());
    };
    let mutations: [fn(&mut Key); 7] = [
        |k| k.format.clear(),
        |k| k.manifest.clear(),
        |k| k.ort.clear(),
        |k| k.arch.clear(),
        |k| k.rate *= 2,
        |k| k.frame /= 2,
        |k| k.vad.clear(),
    ];
    for mutate in mutations {
        let mut request = key();
        mutate(&mut request);
        rejects(request);
    }
    for index in 0..3 {
        let mut adapter = key();
        adapter.adapter[index].clear();
        rejects(adapter);
        let mut primary = key();
        primary.primary[index].clear();
        rejects(primary);
        let mut probe = key();
        probe.probe.as_mut().unwrap()[index].clear();
        rejects(probe);
    }
}

#[cfg(unix)]
#[test]
fn never_replace_an_existing_output_or_read_through_a_cache_symlink() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().canonicalize().unwrap().join("trace.json");
    super::output(&path);
    assert!(std::panic::catch_unwind(|| read_cache(&path)).is_err());
    fs::write(&path, b"original").unwrap();
    let link = path.with_file_name("alias");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    assert!(std::panic::catch_unwind(|| read_cache(&link)).is_err());
    for occupied in [&path, &link] {
        assert!(std::panic::catch_unwind(|| super::output(occupied)).is_err());
    }
    assert_eq!(read_cache(&path), b"original");
    fs::remove_file(&path).unwrap();
    assert!(std::panic::catch_unwind(|| super::output(&link)).is_err());
}

#[test]
#[should_panic(expected = "missing engine")]
fn a_primary_only_recording_cannot_supply_a_secondary() {
    let mut source = key();
    source.bank = false;
    source.verify(&key());
}

#[test]
#[should_panic(expected = "missing engine")]
fn a_missing_probe_cannot_be_requested() {
    let mut source = key();
    source.probe = None;
    source.verify(&key());
}

#[test]
#[should_panic(expected = "incomplete bank")]
fn missing_wave() {
    Archive::decode(&Archive::encode(recorded()), &key(), 2);
}

#[test]
#[should_panic(expected = "incomplete frame scores")]
fn partial_scores() {
    let mut data = recorded();
    data.waves[0].scores.pop();
    Archive::decode(&Archive::encode(data), &key(), 1);
}

#[test]
#[should_panic(expected = "invalid probability")]
fn invalid_vad_bits() {
    let mut data = recorded();
    data.waves[0].scores[0].vad = f32::NAN.to_bits();
    Archive::decode(&Archive::encode(data), &key(), 1);
}

#[test]
#[should_panic(expected = "missing or extra secondary score")]
fn a_failed_bank_is_not_a_zero() {
    let mut data = recorded();
    data.waves[0].scores[1].bank = None;
    Archive::decode(&Archive::encode(data), &key(), 1);
}

#[test]
#[should_panic(expected = "invalid cache encoding")]
fn truncated_file() {
    let mut bytes = Archive::encode(recorded());
    bytes.pop();
    Archive::decode(&bytes, &key(), 1);
}

#[test]
#[should_panic(expected = "cache integrity failure")]
fn valid_but_reordered_probabilities() {
    let bytes = Archive::encode(recorded());
    let mut archive: Archive = serde_json::from_slice(&bytes).unwrap();
    archive.bank.waves[0].scores.swap(0, 1);
    Archive::decode(&serde_json::to_vec(&archive).unwrap(), &key(), 1);
}

#[test]
#[should_panic(expected = "different case")]
fn same_wave_different_id() {
    let audio = pcm();
    let mut other = signal(&audio);
    other.id = "test-b".into();
    Cursor::begin(other, audio, recorded().waves.pop_front(), &key());
}

#[test]
#[should_panic(expected = "different case")]
fn changed_pcm_under_same_wav_label() {
    let mut audio = pcm();
    Arc::make_mut(&mut audio)[17] = 0.1249;
    Cursor::begin(signal(&audio), audio, recorded().waves.pop_front(), &key());
}

#[test]
#[should_panic(expected = "model input mismatch")]
fn vad_wake_inputs_must_match() {
    let cursor = recording();
    let audio = pcm();
    cursor.vad(&audio[..FRAME_SAMPLES], || Ok(0.)).unwrap();
    cursor
        .wake(&audio[FRAME_SAMPLES..], || Ok(output(0)))
        .unwrap();
}

#[test]
#[should_panic(expected = "unexpected model reset")]
fn no_model_reset_midstream() {
    let cursor = recording();
    cursor.vad(&pcm()[..FRAME_SAMPLES], || Ok(0.)).unwrap();
    cursor.reset_vad();
}

#[test]
#[should_panic(expected = "unexpected wake call")]
fn no_wake_without_vad() {
    recording()
        .wake(&pcm()[..FRAME_SAMPLES], || Ok(output(0)))
        .unwrap();
}

#[test]
#[should_panic(expected = "incomplete inference sequence")]
fn no_unfinished_wave() {
    let cursor = recording();
    cursor.vad(&pcm()[..FRAME_SAMPLES], || Ok(0.)).unwrap();
    cursor.finish();
}

#[test]
fn replay_of_the_same_scores_preserves_the_ordinary_trace_and_raw_probe() {
    use crate::probe_input::Input;
    let bytes = Archive::encode(recorded());
    let mut split = Input::Subordinate(None);
    let mut traces = Vec::new();
    for with_probe in [false, true] {
        let mut request = key();
        if !with_probe {
            request.probe = None;
        }
        let mut data = Archive::decode(&bytes, &request, 1);
        let audio = pcm();
        let cursor = Cursor::begin(
            signal(&audio),
            audio.clone(),
            data.waves.pop_front(),
            &request,
        );
        cursor.reset_vad();
        cursor.reset_wake();
        let mut trace = Vec::new();
        for (i, samples) in audio.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
            cursor.vad(samples, || panic!("native VAD")).unwrap();
            let raw = cursor.wake(samples, || panic!("native wake")).unwrap();
            let bank = if with_probe {
                let score = split.additional(raw, Some(0.9)).unwrap();
                assert_eq!(split.score(), output(i).probe);
                score
            } else {
                raw.additional(None).unwrap()
            };
            trace.push([raw.primary, bank.unwrap(), raw.native_ms]);
        }
        cursor.finish();
        traces.push(trace);
    }
    assert_eq!(traces[0], traces[1]);
}

#[test]
fn native_and_replayed_subordinate_trials_require_the_reference_heads() {
    let mut request = key();
    request.primary[0] = PRIMARY_HEAD.into();
    assert!(!request.subordinate_heads());
    request.probe.as_mut().unwrap()[0] = P12_HEAD.into();
    assert!(request.subordinate_heads());
    request.bank = false;
    assert!(!request.subordinate_heads());
    request.bank = true;
    request.probe.as_mut().unwrap()[1].clear();
    assert!(!request.subordinate_heads());
    request.probe = None;
    assert!(!request.subordinate_heads());
}

#[test]
fn only_the_new_policy_carries_the_nonmerge_marker() {
    let ordinary = json!({
        "threshold":0.40_f32,"settle_ms":0_u64,"probe_min":Some(0.90_f32),
        "probe_delay_ms":0_u64,
    });
    let mut separate = ordinary.clone();
    separate["probe_subordinate"] = json!(true);
    assert_eq!(policy(0.40, 0, 0, Some(0.90), false, 0), ordinary);
    assert_eq!(policy(0.40, 0, 0, Some(0.90), true, 0), separate);
}

#[test]
fn guard_pressure_distinguishes_both_trials_and_preserves_the_control_policy() {
    use std::ffi::OsStr;

    let mut request = key();
    request.primary[0] = PRIMARY_HEAD.into();
    request.probe = None;
    for (manifest, sha) in GUARD_CACHES {
        request.manifest = manifest.into();
        for (flag, expected) in [("0", 0), ("3", 3), ("9", 9)] {
            let count = guard_pressure(OsStr::new(flag), &request, Some(sha), 0.4, 0, false);
            assert_eq!(count, expected);
            let mut expected_policy = json!({
                "threshold":0.40_f32, "settle_ms":0, "probe_min":null, "probe_delay_ms":0
            });
            if expected != 0 {
                expected_policy["guard_rejections"] = json!(expected);
            }
            assert_eq!(policy(0.40, 0, 0, None, false, count), expected_policy);
        }
    }
}

#[test]
fn guard_pressure_keeps_the_ba14_inventory_separate_from_gp1_and_ba15() {
    use std::ffi::OsStr;

    let mut request = key();
    request.primary[0] = PRIMARY_HEAD.into();
    request.probe = None;
    for (i, (manifest, pin)) in SCREEN_CACHES.into_iter().enumerate() {
        request.manifest = manifest.into();
        let malformed = <OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(b"ba14/3\xff");
        assert!(
            std::panic::catch_unwind(|| {
                guard_pressure(malformed, &request, Some(pin), 0.4, 0, false)
            })
            .is_err()
        );
        for (flag, count) in [("ba14/0", 0), ("ba14/3", 3), ("ba14/9", 9)] {
            let test = |flag: &str, req: &Key, cache: Option<&str>, threshold, settle, paced| {
                std::panic::catch_unwind(|| {
                    guard_pressure(OsStr::new(flag), req, cache, threshold, settle, paced)
                })
            };
            assert_eq!(
                test(flag, &request, Some(pin), 0.4, 0, false).unwrap(),
                count
            );
            for wrong in [
                None,
                Some(GUARD_CACHES[i].1),
                Some(SCREEN_CACHES[(i + 1) % 3].1),
                Some(ADDRESSED_CACHE),
            ] {
                assert!(test(flag, &request, wrong, 0.4, 0, false).is_err());
            }
            for wrong in [
                "0",
                "3",
                "9",
                "ba14",
                "ba14/03",
                "ba14/1",
                "ba14/3 ",
                "ba14/ba14/3",
            ] {
                assert!(test(wrong, &request, Some(pin), 0.4, 0, false).is_err());
            }
            let mut other = request.clone();
            other.manifest = ADDRESSED.0.into();
            assert!(test(flag, &other, Some(ADDRESSED_CACHE), 0.4, 0, false).is_err());
            let mut probe = request.clone();
            probe.probe = key().probe;
            assert!(test(flag, &probe, Some(pin), 0.4, 0, false).is_err());
            let mut unbanked = request.clone();
            unbanked.bank = false;
            assert!(test(flag, &unbanked, Some(pin), 0.4, 0, false).is_err());
            let mut wrong = request.clone();
            wrong.primary[0] = P12_HEAD.into();
            assert!(test(flag, &wrong, Some(pin), 0.4, 0, false).is_err());
            assert!(test(flag, &request, Some(pin), 0.45, 0, false).is_err());
            assert!(test(flag, &request, Some(pin), 0.4, 720, false).is_err());
            assert!(test(flag, &request, Some(pin), 0.4, 0, true).is_err());
        }
    }
}

#[test]
fn guard_pressure_demands_canonical_flags_matching_read_cache_and_ordinary_heads() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let (manifest, sha) = GUARD_CACHES[0];
    let mut request = key();
    request.manifest = manifest.into();
    request.primary[0] = PRIMARY_HEAD.into();
    request.probe = None;
    let rejects = |flag: &OsStr, request: &Key, cache: Option<&str>, threshold, settle, paced| {
        assert!(
            std::panic::catch_unwind(|| {
                guard_pressure(flag, request, cache, threshold, settle, paced)
            })
            .is_err()
        );
    };
    for flag in ["", "00", "+3", "03", "-9", "1", "6", "10", "3 ", "0.0"] {
        rejects(OsStr::new(flag), &request, Some(sha), 0.4, 0, false);
    }
    rejects(
        OsStr::from_bytes(&[0xff]),
        &request,
        Some(sha),
        0.4,
        0,
        false,
    );
    for flag in ["0", "3", "9"].map(OsStr::new) {
        rejects(flag, &request, None, 0.4, 0, false);
        rejects(flag, &request, Some(GUARD_CACHES[1].1), 0.4, 0, false);
        rejects(flag, &request, Some(sha), 0.45, 0, false);
        rejects(flag, &request, Some(sha), 0.4, 720, false);
        rejects(flag, &request, Some(sha), 0.4, 0, true);
        let mutations: [fn(&mut Key); 4] = [
            |k| k.primary[0].clear(),
            |k| k.bank = false,
            |k| k.probe = key().probe,
            |k| k.manifest = PAIRS.0.into(),
        ];
        for mutate in mutations {
            let mut other = request.clone();
            mutate(&mut other);
            rejects(flag, &other, Some(sha), 0.4, 0, false);
        }
    }
}

#[test]
fn ba14_only_replays_the_registered_ba1_caches_and_both_heads() {
    let mut request = key();
    request.primary[0] = PRIMARY_HEAD.into();
    request.probe.as_mut().unwrap()[0] = P12_HEAD.into();
    let reject = |sub, req: &Key, pin: Option<&str>| {
        assert!(std::panic::catch_unwind(|| require_screen(sub, req, pin)).is_err());
    };
    for (i, (manifest, pin)) in SCREEN_CACHES.into_iter().enumerate() {
        request.manifest = manifest.into();
        reject(true, &request, Some(ADDRESSED_CACHE));
        require_screen(true, &request, Some(pin));
        reject(false, &request, Some(pin));
        reject(true, &request, None);
        reject(true, &request, Some(SCREEN_CACHES[(i + 1) % 3].1));
        reject(true, &request, Some(GUARD_CACHES[i].1));
        assert!(!GUARD_CACHES.contains(&(manifest, pin)));
        assert!(
            std::panic::catch_unwind(|| {
                require_rearm(std::ffi::OsStr::new("1"), true, &request, Some(pin));
            })
            .is_err()
        );
        let mut wrong = request.clone();
        wrong.probe = None;
        reject(true, &wrong, Some(pin));
        let mut wrong = request.clone();
        wrong.primary[0] = P12_HEAD.into();
        reject(true, &wrong, Some(pin));
    }
    request.manifest = ADDRESSED.0.into();
    require_screen(true, &request, Some(ADDRESSED_CACHE));
    reject(false, &request, Some(ADDRESSED_CACHE));
    reject(true, &request, None);
    for (_, pin) in SCREEN_CACHES {
        reject(true, &request, Some(pin));
    }
    assert!(
        std::panic::catch_unwind(|| {
            require_rearm(
                std::ffi::OsStr::new("1"),
                true,
                &request,
                Some(ADDRESSED_CACHE),
            );
        })
        .is_err()
    );
    let mut single = request.clone();
    single.probe = None;
    reject(true, &single, Some(ADDRESSED_CACHE));
    request.manifest = PAIRS.0.into();
    reject(true, &request, Some(PAIRS_CACHE));
}

#[test]
fn rearm_only_accepts_the_four_exact_replay_pairs_and_subordinate_input() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let yes = OsStr::new("1");
    let mut request = key();
    request.primary[0] = PRIMARY_HEAD.into();
    request.probe.as_mut().unwrap()[0] = P12_HEAD.into();
    for (manifest, sha) in GUARD_CACHES.into_iter().chain([(PAIRS.0, PAIRS_CACHE)]) {
        request.manifest = manifest.into();
        require_rearm(yes, true, &request, Some(sha));
        let reject = |flag: &OsStr, sub, req: &Key, cache: Option<&str>| {
            assert!(std::panic::catch_unwind(|| require_rearm(flag, sub, req, cache)).is_err());
        };
        for flag in ["", "0", "01", "+1", "1 ", "true", "ra1"] {
            reject(OsStr::new(flag), true, &request, Some(sha));
        }
        reject(OsStr::from_bytes(&[0xff]), true, &request, Some(sha));
        reject(yes, false, &request, Some(sha));
        reject(yes, true, &request, None);
        reject(yes, true, &request, Some("not-the-cache"));
        let mut other = request.clone();
        other.manifest = if manifest == PAIRS.0 {
            BANKS[0].0
        } else {
            PAIRS.0
        }
        .into();
        reject(yes, true, &other, Some(sha));
        other.manifest = BANKS[4].0.into();
        reject(yes, true, &other, Some(sha));
        other = request.clone();
        other.probe = None;
        reject(yes, true, &other, Some(sha));
    }
}

#[test]
fn rearm_report_is_explicit_ordered_and_cannot_claim_an_early_or_unsourced_delivery() {
    let mut report = json!({"cases":3, "policy":policy(0.4, 0, 0, Some(0.90), true, 0)});
    assert!(report.get("probe_rearm_report").is_none());
    assert!(report["policy"].get("probe_rearm").is_none());
    let cases = vec![
        rearm_event("idle", 110, LabProbeRearm::default().frames()),
        rearm_event("armed", 110, [Some(42), None]),
        rearm_event("sent", 110, [Some(42), Some(110)]),
    ];
    report_rearm(&mut report, cases);
    assert_eq!(report["policy"]["probe_subordinate"], true);
    assert_eq!(report["policy"]["probe_rearm"], "ra1");
    assert_eq!(
        report["probe_rearm_report"],
        json!({
            "schema":"nexa-synthetic-rearm-v1",
            "cases":[
                {"id":"idle","armed":null,"enqueued":null},
                {"id":"armed","armed":42,"enqueued":null},
                {"id":"sent","armed":42,"enqueued":110}
            ]
        })
    );
    for invalid in [
        [None, Some(109)],
        [Some(26), None],
        [Some(111), None],
        [Some(80), Some(70)],
        [Some(80), Some(104)],
        [Some(80), Some(111)],
    ] {
        assert!(std::panic::catch_unwind(|| rearm_event("bad", 110, invalid)).is_err());
    }
}
