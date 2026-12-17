//! HF19. Change only Silero's streaming history before each sealed window.
use super::super::{FRAME_BYTES, FRAME_SAMPLES, FRAMES, SILERO_CHUNK, STEPS, Silero, infer, scan};
use super::{BYTES, Model, WINDOWS, live_peaks, local_model, sealed_grid};
use crate::traits::{AudioError, VadEngine};
use serde::{Serialize, Serializer};
use zeroize::Zeroizing;

type Bits = [u32; FRAMES];

fn histories(data: &[[u8; BYTES]]) -> [(&'static str, &[u8]); 10] {
    [
        ("cold", &[]),
        ("phase", &[0; 2 * 256]),
        ("zero24", &data[180][FRAME_BYTES..]),
        ("zero25", &data[180]),
        ("white24", &data[144][FRAME_BYTES..]),
        ("white25", &data[144]),
        ("main24", &data[0][FRAME_BYTES..]),
        ("main25", &data[0]),
        ("edge24", &data[1][FRAME_BYTES..]),
        ("edge25", &data[1]),
    ]
}

fn active(live: &mut Silero, prefix: &[u8], pcm: &[u8; BYTES]) -> Result<Bits, AudioError> {
    live.reset();
    assert!(live.pending.is_empty());
    assert!(
        live.state
            .iter()
            .chain(&live.context)
            .all(|s| s.to_bits() == 0)
    );
    let mut frame = Zeroizing::new([0.; FRAME_SAMPLES]);
    let mut push = |live: &mut Silero, raw: &[u8]| {
        let (samples, rest) = raw.as_chunks::<2>();
        assert!(rest.is_empty());
        let input = &mut frame[..samples.len()];
        for (dst, pair) in input.iter_mut().zip(samples) {
            *dst = f32::from(i16::from_le_bytes(*pair)) / 32_768.;
        }
        live.speech_probability(input)
    };
    // The phase arm queues exactly half a chunk. Never pad or flush it,
    // and never pool an earlier peak into the first target frame.
    for raw in prefix.chunks(FRAME_BYTES) {
        let p = push(live, raw)?;
        if raw.len() < FRAME_BYTES {
            assert_eq!(raw.len(), 2 * 256);
            assert_eq!(p.to_bits(), 0);
            assert_eq!(live.pending.len(), 256);
            assert!(
                live.pending
                    .iter()
                    .chain(&live.state)
                    .chain(&live.context)
                    .all(|s| s.to_bits() == 0)
            );
        }
    }
    assert_eq!(live.pending.len(), (prefix.len() / 2) % SILERO_CHUNK);
    let mut bits = [0; FRAMES];
    for (dst, raw) in bits.iter_mut().zip(pcm.as_chunks::<FRAME_BYTES>().0) {
        *dst = push(live, raw)?.to_bits();
    }
    assert_eq!(
        live.pending.len(),
        ((prefix.len() + BYTES) / 2) % SILERO_CHUNK
    );
    Ok(bits)
}

// Trace the same worker loop as HF5-V, then check the worker result
// against both the trace and the cold live detector.
fn worker(model: &Model, pcm: &[u8; BYTES], cold: Bits) -> Result<bool, &'static str> {
    let mut actual = [0.0_f32; FRAMES];
    let mut n = 0;
    let traced = scan(
        pcm,
        &|| true,
        || model.open(),
        |vad, audio, state| {
            let p = infer(vad, audio, state)?;
            n += 1;
            let frame = (n * SILERO_CHUNK - 1) / FRAME_SAMPLES;
            actual[frame] = actual[frame].max(p);
            Some(p)
        },
    );
    assert_eq!(n, STEPS);
    assert!(actual.map(f32::to_bits) == cold);
    let peer = model.assess(pcm, &|| true).ok_or("incomplete assessment")?;
    assert_eq!(traced, Some(peer));
    assert_eq!(
        peer,
        cold.windows(3)
            .any(|run| run.iter().all(|&p| f32::from_bits(p) >= 0.5))
    );
    Ok(peer)
}

// Stream the object in visit order, including the reverse pass. A JSON
// value backed by a sorted map would erase the traversal order.
struct Peaks<'a>(&'a [(&'static str, Bits)]);

impl Serialize for Peaks<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(arm, bits)| (*arm, bits)))
    }
}

#[derive(Serialize)]
struct Row<'a> {
    order: &'static str,
    index: usize,
    pcm_sha256: &'a str,
    peer: bool,
    peaks: Peaks<'a>,
}

#[test]
#[ignore = "HF19: sealed synthetic windows, local Python and CPU Silero required"]
fn measured_peer_context() -> Result<(), Box<dyn std::error::Error>> {
    let grid = sealed_grid()?;
    let data = grid.pcm.as_chunks::<BYTES>().0;
    assert!(data[180].iter().all(|&b| b == 0));
    let path = local_model()?;
    let model = Model::load(&path).ok_or("calibration mismatch")?;
    let mut first = Vec::with_capacity(WINDOWS);
    for (order, reverse) in [("forward", false), ("reverse", true)] {
        let mut live = Silero::open(&path)?;
        let mut arms = histories(data);
        if reverse {
            arms.reverse();
        }
        for step in 0..WINDOWS {
            let index = if reverse { WINDOWS - 1 - step } else { step };
            let pcm = &data[index];
            let cold = live_peaks(&path, pcm)?.map(f32::to_bits);
            let peer = worker(&model, pcm, cold)?;
            let mut peaks = Vec::with_capacity(arms.len());
            for (name, prefix) in arms {
                let bits = active(&mut live, prefix, pcm)?;
                if name == "cold" {
                    assert!(bits == cold);
                }
                peaks.push((name, bits));
            }
            if reverse {
                let (expected, forward): (bool, Vec<_>) =
                    first.pop().ok_or("missing forward row")?;
                assert_eq!(peer, expected);
                assert!(peaks.iter().eq(forward.iter().rev()));
            }
            let row = Row {
                order,
                index,
                pcm_sha256: &grid.hashes[index],
                peer,
                peaks: Peaks(&peaks),
            };
            println!("HF19 {}", serde_json::to_string(&row)?);
            if !reverse {
                first.push((peer, peaks));
            }
        }
    }
    assert!(first.is_empty());
    Ok(())
}
