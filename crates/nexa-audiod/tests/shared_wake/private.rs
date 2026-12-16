//! PC1. No service connection or recording output. This test calls only
//! the pinned head, bypassing the production gate in a voice-lab build.
use super::*;

#[test]
#[ignore = "348 pinned synthetic waves, four CPU ONNX models"]
fn synthetic_private_crossings() {
    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap()).join("wakeword");
    let manifest = checked(&root.join("manifest.jsonl"), TUNE);
    let cases: Vec<Case> = std::str::from_utf8(&manifest)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(cases.len(), 348);
    assert_eq!(
        cases
            .iter()
            .map(|row| &row.id)
            .collect::<HashSet<_>>()
            .len(),
        cases.len()
    );
    for (name, pin) in MODELS {
        checked(&models.join(name), pin);
    }
    init_cpu().unwrap();
    let main = models.join("nexa.onnx");
    let p12 = models.join("probe-12.onnx");
    let mut base = OpenWakeWord::open(&main).unwrap();
    let mut independent = OpenWakeWord::open(&p12).unwrap();
    let mut measured = OpenWakeWord::open(&main).unwrap();
    // Changing the optional model must not touch the primary's history.
    let filler = [0.01; FRAME_SAMPLES];
    for _ in 0..32 {
        assert_eq!(
            measured.wake_score(&filler).unwrap(),
            base.wake_score(&filler).unwrap()
        );
    }
    let invalid = tempfile::tempdir().unwrap();
    let bad = invalid.path().join("wrong.onnx");
    let link = invalid.path().join("link.onnx");
    fs::write(&bad, [0; 4837]).unwrap();
    std::os::unix::fs::symlink(&p12, &link).unwrap();
    for path in [&bad, &link, &main, &invalid.path().join("absent")] {
        assert!(!measured.enable_private_meter(path));
        assert!(measured.lab_private_crossing().is_none());
        assert_eq!(
            measured.wake_score(&filler).unwrap(),
            base.wake_score(&filler).unwrap()
        );
    }
    assert!(measured.enable_private_meter(&p12));
    assert!(measured.lab_private_crossing().is_some());
    let mut n = 0;
    let mut primary = 0;
    let mut probe = 0;
    let mut both = 0;
    let mut timing = Vec::new();
    for (i, row) in cases.iter().enumerate() {
        let pcm = row.frames(&root);
        independent.reset();
        base.reset();
        measured.reset();
        assert!(measured.lab_private_crossing().is_none());
        // Start both shared-history primaries with identical earlier noise.
        // The independent P12 has not seen any of that material.
        for k in 0..33 {
            let prior = [if (i + k) % 2 == 0 { 0.017 } else { -0.09 }; FRAME_SAMPLES];
            assert_eq!(
                base.wake_score(&prior).unwrap(),
                measured.wake_score(&prior).unwrap()
            );
        }
        for (j, frame) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
            let a = base.wake_score(frame).unwrap();
            let b = measured.wake_score(frame).unwrap();
            let c = independent.wake_score(frame).unwrap();
            assert_eq!(a.to_bits(), b.to_bits());
            if j < 32 {
                continue;
            }
            let tick = Instant::now();
            let crossed = measured.lab_private_crossing().unwrap();
            timing.push(elapsed_ns(tick));
            assert_eq!(crossed, c >= 0.90, "case {i} frame {j}");
            n += 1;
            primary += u64::from(a >= 0.40);
            probe += u64::from(crossed);
            both += u64::from(crossed && a >= 0.40);
        }
    }
    for (name, pin) in MODELS {
        checked(&models.join(name), pin);
    }
    assert!(both > 0 && primary > both && probe > both);
    let time = distribution(timing);
    let report = json!({
        "schema": "nexa-private-wake-pc1", "manifest_sha256": TUNE,
        "weights": MODELS, "waves": cases.len(), "eligible": n,
        "primary":primary, "probe":probe, "both":both,
        "timing":time, "test":sha(include_bytes!("private.rs")),
        "head":sha(include_bytes!("../../src/hw/onnx/wake/private.rs")),
    });
    println!("{report}");
    assert!(time["p99_ns"].as_u64().unwrap() < 1_000_000);
}
