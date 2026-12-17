//! HF5-C. Only the fixed synthetic grid can emit numerical VAD witnesses.
use super::{BYTES, Model, live_peaks, local_model};
use ring::digest::{SHA256, digest};
use std::{fmt::Write as _, path::Path, process::Command, time::Instant};

const WINDOWS: usize = 184;
const ORDER: &str = "628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100";

fn sha256(bytes: &[u8]) -> Result<String, std::fmt::Error> {
    let mut output = String::with_capacity(64);
    for b in digest(&SHA256, bytes).as_ref() {
        write!(output, "{b:02x}")?;
    }
    Ok(output)
}

mod context;
mod reset;

struct Grid {
    pcm: Vec<u8>,
    hashes: Vec<String>,
}

fn sealed_grid() -> Result<Grid, Box<dyn std::error::Error>> {
    let root = std::env::var_os("NEXA_LAB_ROOT").ok_or("missing lab")?;
    let python = std::env::var_os("NEXA_LAB_PYTHON").ok_or("missing interpreter")?;
    let lab = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests-v2/voice_lab");
    let generator = r#"
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from peer_voice import windows
for _, raw, _ in windows(Path(sys.argv[2])):
    sys.stdout.buffer.write(raw.tobytes())
"#;
    let output = Command::new(python)
        .args(["-IB", "-c", generator])
        .arg(lab)
        .arg(root)
        .output()?;
    assert!(output.status.success());
    assert_eq!(output.stdout.len(), WINDOWS * BYTES);
    let data = output.stdout.as_chunks::<BYTES>().0.iter();
    let hashes = data
        .clone()
        .map(|pcm| sha256(pcm))
        .collect::<Result<Vec<_>, _>>()?;
    let order = hashes.join("\n") + "\n";
    assert_eq!(sha256(order.as_bytes())?, ORDER);
    Ok(Grid {
        pcm: output.stdout,
        hashes,
    })
}

#[test]
#[ignore = "HF5-C: pinned synthetic grid, local Python and local Silero required"]
fn measured_peer_windows() -> Result<(), Box<dyn std::error::Error>> {
    let Grid { pcm, hashes } = sealed_grid()?;
    let data = pcm.as_chunks::<BYTES>().0.iter();
    let model = local_model()?;
    let observer = Model::load(&model).ok_or("calibration mismatch")?;
    let mut costs = Vec::with_capacity(WINDOWS);
    for (pcm, hash) in data.zip(hashes) {
        let reference = live_peaks(&model, pcm)?;
        let start = Instant::now();
        let detected = observer
            .assess(pcm, &|| true)
            .ok_or("incomplete observation")?;
        costs.push(start.elapsed().as_micros());
        let witness = serde_json::json!({
            "pcm_sha256": hash, "peaks": reference.map(f32::to_bits), "detected": detected
        });
        println!("HF5 {witness}");
    }
    costs.sort_unstable();
    let at = |p: usize| costs[(p * WINDOWS).div_ceil(100) - 1];
    println!("HF5 us_p50_p95_p99_max {:?}", [50, 95, 99, 100].map(at));
    Ok(())
}
