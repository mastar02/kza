//! A test-only, single, immutable synthetic corpus. Neither the production
//! binary nor the private API can enter this path or export PCM.
use super::Levels;
use crate::pipeline::review::archive::signal_dsp::{self, Profile};
use ring::digest::{SHA256, digest};
use std::fmt::Write;
use std::io::{self, Read};
use zeroize::Zeroizing;

const RECORDS: usize = 152 + 975 * 2;
const WIDTH: usize = 36;
const SEAL: &str = "1f2c71e11f70589e42837a695b6217c4f6751b758ccd6bc8d227e3394fd2f854";

fn hash(bytes: &[u8]) -> String {
    digest(&SHA256, bytes)
        .as_ref()
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            write!(&mut out, "{byte:02x}").expect("infallible");
            out
        })
}

fn exact(reader: &mut impl Read, n: usize) -> Zeroizing<Vec<u8>> {
    let mut buf = Zeroizing::new(vec![0_u8; n]);
    reader
        .read_exact(&mut buf)
        .expect("truncated synthetic bank");
    buf
}

#[test]
#[ignore = "SB1 synthetic NumPy cross-check only. Requires the pinned stdin supplied by signal_bands_verify.py"]
fn sb1_pinned_bank() {
    let mut reader = io::stdin().lock();
    let manifest = exact(&mut reader, RECORDS * WIDTH);
    assert!(hash(&manifest) == SEAL, "unexpected SB1 manifest");
    let mut rows = Vec::with_capacity(RECORDS * 3);
    let (records, tail) = manifest.as_chunks::<WIDTH>();
    assert!(tail.is_empty());
    for item in records {
        let (n, expected) = item.split_at(4);
        let samples = u32::from_le_bytes(n.try_into().expect("width")) as usize;
        assert!((1..=super::MAX_SAMPLES).contains(&samples));
        let units = exact(&mut reader, 2 * samples);
        assert!(
            digest(&SHA256, &units).as_ref() == expected,
            "changed SB1 input"
        );
        let pcm = signal_dsp::expand_s16(&units).expect("synthetic");
        for p in [Profile::Neutral, Profile::Peak, Profile::Hp100] {
            let rendered = Zeroizing::new(signal_dsp::render(&pcm, p).expect("profile"));
            let before = hash(&rendered);
            let levels = Levels::for_trial(&rendered).expect("levels");
            assert_eq!(before, hash(&rendered));
            assert_eq!(levels.samples as usize, samples);
            assert_eq!(levels.bands.is_some(), levels.peak_abs > 0);
            rows.push((before, levels.bands));
        }
    }
    assert_eq!(reader.read(&mut [0]).expect("SB1 end"), 0);
    // Only synthetic manifests authenticated above can reach this line.
    println!(
        "\nSB1_BANK {}",
        serde_json::to_string(&rows).expect("synthetic rows")
    );
}
