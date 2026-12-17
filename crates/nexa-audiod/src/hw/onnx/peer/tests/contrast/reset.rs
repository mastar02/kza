//! HF20 test-only bridge. Only the exact, ordered HF5-C grid is eligible.
use super::{BYTES, Model, live_peaks, local_model, sealed_grid};
use zeroize::Zeroizing;

type Inputs = (Model, Zeroizing<Vec<u8>>, Vec<[f32; 25]>);

impl Model {
    pub(crate) fn reset_grid() -> Result<Inputs, Box<dyn std::error::Error>> {
        let pcm = Zeroizing::new(sealed_grid()?.pcm);
        let path = local_model()?;
        let model = Model::load(&path).ok_or("HF20 calibration mismatch")?;
        let peaks = pcm
            .as_chunks::<BYTES>()
            .0
            .iter()
            .map(|raw| live_peaks(&path, raw))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((model, pcm, peaks))
    }
}
