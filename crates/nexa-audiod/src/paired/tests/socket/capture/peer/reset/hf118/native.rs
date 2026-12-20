//! Linux lab only. Model::reset_grid authenticates every synthetic S16
//! window in order, verifies Silero and initializes the offline CPU runtime.
use super::worker::Condition;
use super::*;
use crate::hw::onnx::{OpenWakeWord, peer::Model};
use std::path::PathBuf;

fn primary() -> PathBuf {
    let dir = PathBuf::from(std::env::var_os("NEXA_LAB_MODELS").unwrap()).join("wakeword");
    assert!(dir.is_absolute() && dir.is_dir() && !dir.is_symlink());
    for (name, pin) in [
        (
            "nexa.onnx",
            "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
        ),
        (
            "melspectrogram.onnx",
            "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
        ),
        (
            "embedding_model.onnx",
            "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
        ),
    ] {
        assert_eq!(pin.len(), 64);
        let path = dir.join(name);
        let meta = path.symlink_metadata().unwrap();
        assert!(meta.is_file() && meta.len() <= 64 * 1024 * 1024);
        let hash = digest(&SHA256, &std::fs::read(path).unwrap());
        assert!(
            hash.as_ref()
                .iter()
                .zip(pin.as_bytes().as_chunks::<2>().0)
                .all(|(&byte, hex)| byte
                    == u8::from_str_radix(std::str::from_utf8(hex).unwrap(), 16).unwrap())
        );
    }
    dir.join("nexa.onnx")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "HF118-S: sealed synthetic HF5 grid and local CPU models only"]
async fn measured_reset_stereo() -> Result<(), Box<dyn std::error::Error>> {
    let (model, pcm, peaks) =
        Model::reset_grid().map_err(|_| "HF118 synthetic reference unavailable")?;
    assert_eq!(peaks.len(), WINDOWS);
    let mut study = Study {
        pcm,
        peaks,
        vad: Arc::new(move |pcm, valid| model.assess(pcm, valid)),
        reference: Vec::new(),
    };
    let path = primary();
    let detector = || OpenWakeWord::open(&path).map_err(|_| "HF118 primary unavailable");
    let reference = study.references(&mut detector()?);
    assert!((1..WINDOWS as u64).contains(&reference["voice_positive"].as_u64().unwrap()));
    let study = Arc::new(study);
    let mut engines: Vec<Wake> = Vec::new();
    let mut prep = Vec::new();
    for _ in 0..4 {
        let start = Instant::now();
        let engine = detector()?;
        prep.push(start.elapsed());
        engines.push(Arc::new(Mutex::new(Box::new(engine))));
    }
    assert!(primary() == path);
    println!(
        "HF118 {}",
        serde_json::json!({"reference":reference,"load_us":stats::percentiles(&mut prep)})
    );
    let mut pass = true;
    for (condition, n) in [(Condition::Identity, WINDOWS), (Condition::Levels, 180)] {
        for row in [
            stats::compare::<1>(&study, &engines, condition, n).await,
            stats::compare::<4>(&study, &engines, condition, n).await,
        ] {
            println!("HF118 {row}");
            pass &= row["pass"] == true;
        }
    }
    for condition in [Condition::NoPeer, Condition::Short, Condition::Expired] {
        let row = worker::batch::<1>(&study, Some(&engines), 0, condition, &Arc::default())
            .await
            .pop()
            .unwrap();
        assert!(!row.complete(true) && !row.pair);
        assert_eq!(row.peer, condition == Condition::Short);
        assert_eq!(
            row.trace.oww.len(),
            usize::from(condition == Condition::Short)
        );
    }
    println!(
        "HF118 {}",
        serde_json::json!({"controls_excluded":3,"pass":pass})
    );
    assert!(pass, "HF118 incomplete, inconsistent, or over budget");
    Ok(())
}
