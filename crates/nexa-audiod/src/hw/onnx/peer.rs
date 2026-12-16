//! HF5-V. A fresh, off-capture Silero instance measures one authorized
//! interval. Only the sustained-voice bit can leave this worker.
use std::{io::Read, path::Path};

use ort::value::TensorRef;
use zeroize::{Zeroize, Zeroizing};

use super::{SILERO_CHUNK, SILERO_CONTEXT, Silero};
use crate::dsp::{FRAME_SAMPLES, SAMPLE_RATE};

const FRAMES: usize = 25;
const FRAME_BYTES: usize = 2 * FRAME_SAMPLES;
type Window = [f32; SILERO_CONTEXT + SILERO_CHUNK];
type State = [f32; 256];

/// Snapshot the specific export calibrated for this measurement once.
/// A file change cannot silently alter the metric midway through a grant.
/// An unknown export disables HF5 only. The live VAD has its own lifecycle.
pub(crate) struct Model(Vec<u8>);

impl Model {
    pub(crate) fn load(path: &Path) -> Option<Self> {
        use ring::digest::{SHA256, digest};
        const SIZE: u64 = 2_327_524;
        const HASH: [u8; 32] = [
            0x1a, 0x15, 0x3a, 0x22, 0xf4, 0x50, 0x9e, 0x29, 0x2a, 0x94, 0xe6, 0x7d, 0x6f, 0x9b,
            0x85, 0xe8, 0xde, 0xb2, 0x5b, 0x49, 0x88, 0x68, 0x2b, 0x7e, 0x17, 0x4c, 0x65, 0x27,
            0x9d, 0x87, 0x88, 0xe3,
        ];
        let meta = path.symlink_metadata().ok()?;
        if !path.is_absolute() || !meta.is_file() || meta.len() != SIZE {
            return None;
        }
        let mut bytes = Vec::with_capacity(SIZE as usize);
        std::fs::File::open(path)
            .ok()?
            .take(SIZE + 1)
            .read_to_end(&mut bytes)
            .ok()?;
        (digest(&SHA256, &bytes).as_ref() == HASH).then_some(Self(bytes))
    }

    fn open(&self) -> Option<Silero> {
        let model = super::Session::builder()
            .ok()?
            .with_execution_providers([super::CPU::default().build().error_on_failure()])
            .ok()?
            .with_intra_threads(1)
            .ok()?
            .with_inter_threads(1)
            .ok()?
            .commit_from_memory(&self.0)
            .ok()?;
        Silero::from_session(model).ok()
    }

    /// The owner keeps the S16LE buffer in its zeroizing lease. None invalidates
    /// the entire measurement, including any earlier run of high scores.
    pub(crate) fn assess(&self, pcm: &[u8], valid: &dyn Fn() -> bool) -> Option<bool> {
        scan(pcm, valid, || self.open(), infer)
    }
}

fn checked<T>(valid: &dyn Fn() -> bool, operation: impl FnOnce() -> Option<T>) -> Option<T> {
    if !valid() {
        return None;
    }
    let result = operation();
    if !valid() {
        return None;
    }
    result
}

fn scan<M>(
    pcm: &[u8],
    valid: &dyn Fn() -> bool,
    open: impl FnOnce() -> Option<M>,
    mut step: impl FnMut(&mut M, &Window, &mut State) -> Option<f32>,
) -> Option<bool> {
    if pcm.len() != FRAMES * FRAME_BYTES {
        return None;
    }
    let mut sustained = false;
    {
        let mut model = checked(valid, open)?;
        // These are the only owned PCM and recurrent buffers. Never fill
        // Silero.pending or grow/drain a Vec containing samples.
        let mut window = Zeroizing::new([0.; SILERO_CONTEXT + SILERO_CHUNK]);
        let mut state = Zeroizing::new([0.; 256]);
        let mut pending = 0;
        let mut consecutive = 0;
        for frame in pcm.as_chunks::<FRAME_BYTES>().0 {
            let mut peak = 0.0_f32;
            for &pair in frame.as_chunks::<2>().0 {
                window[SILERO_CONTEXT + pending] = f32::from(i16::from_le_bytes(pair)) / 32_768.0;
                pending += 1;
                if pending == SILERO_CHUNK {
                    let p = checked(valid, || step(&mut model, &window, &mut state))?;
                    if !(0.0..=1.0).contains(&p) || !state.iter().all(|x| x.is_finite()) {
                        return None;
                    }
                    peak = peak.max(p);
                    window.copy_within(SILERO_CHUNK.., 0);
                    pending = 0;
                }
            }
            consecutive = if peak >= 0.5 { consecutive + 1 } else { 0 };
            sustained |= consecutive >= 3;
        }
        // Match live framing: 62 complete calls. The last 256 samples
        // (16 ms) remain unscored and are wiped without padding or flush.
    }
    valid().then_some(sustained)
}

fn take_tensor(data: &mut [f32], dst: &mut [f32]) -> Option<()> {
    let matches = data.len() == dst.len();
    if matches {
        dst.copy_from_slice(data);
    }
    data.zeroize();
    matches.then_some(())
}

// Same names, shapes and sample-rate convention as Silero v5+. A separate
// adapter permits a lease check per 512 samples and wiping both outputs,
// without adding callbacks or changing state ownership on the live path.
fn infer(vad: &mut Silero, audio: &Window, state: &mut State) -> Option<f32> {
    let shape: &[usize] = if vad.scalar_rate { &[] } else { &[1] };
    let rate = [i64::from(SAMPLE_RATE)];
    let mut values = vad
        .model
        .run(ort::inputs! {
            "input" => TensorRef::from_array_view(([1, audio.len()], audio.as_slice())).ok()?,
            "state" => TensorRef::from_array_view(([2, 1, 128], state.as_slice())).ok()?,
            "sr" => TensorRef::from_array_view((shape, rate.as_slice())).ok()?,
        })
        .ok()?;
    let mut take = |name: &str, dst: &mut [f32]| {
        let (_, data) = values.get_mut(name)?.try_extract_tensor_mut::<f32>().ok()?;
        take_tensor(data, dst)
    };
    let mut score = 0.;
    let recurrent = take("stateN", state);
    let output = take("output", std::slice::from_mut(&mut score));
    recurrent?;
    output?;
    Some(score)
}

#[cfg(test)]
mod tests;
