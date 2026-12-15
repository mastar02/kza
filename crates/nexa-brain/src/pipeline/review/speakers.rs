//! Anonymous labels for one uninterrupted conversation. There is no lookup
//! by name, account, household or speaker, and no cross-session reference.
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, Zeroizing};

const DIMENSIONS: usize = 192;
const MAX_LABELS: usize = 8;
// Same cosine distance (0.38) and margin as the existing pending grouper.
// An intermediate score does not justify inventing another person.
const MATCH: f32 = 0.62;
const MARGIN: f32 = 0.05;
const DISTINCT: f32 = 0.50;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Speakers {
    centers: Vec<Vec<f32>>,
}

impl Drop for Speakers {
    fn drop(&mut self) {
        self.centers.zeroize();
    }
}

fn normalize(v: &mut [f32]) -> bool {
    if v.len() != DIMENSIONS {
        return false;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-6 {
        return false;
    }
    for x in v {
        *x /= norm;
    }
    true
}

impl Speakers {
    /// Short, overlapping or weak segments still get a transcript. Unknown
    /// is preferable to making a previous speaker appear to say those words.
    pub(super) fn label(&mut self, vector: &[f32], voiced_ms: u32, reliable: bool) -> Option<u8> {
        if voiced_ms < 800 || !reliable {
            return None;
        }
        let mut unit = Zeroizing::new(vector.to_vec());
        if !normalize(&mut unit) {
            return None;
        }
        let mut best = (0, f32::NEG_INFINITY);
        let mut second = f32::NEG_INFINITY;
        for (index, center) in self.centers.iter().enumerate() {
            let score: f32 = center.iter().zip(unit.iter()).map(|(x, y)| x * y).sum();
            if score > best.1 {
                second = best.1;
                best = (index, score);
            } else if score > second {
                second = score;
            }
        }
        if best.1 >= MATCH && best.1 - second >= MARGIN {
            // Modest updates only on long, unambiguous matches.
            if best.1 >= 0.75 && voiced_ms >= 1_500 {
                let current = self.centers.get_mut(best.0)?;
                for (x, y) in current.iter_mut().zip(unit.iter()) {
                    *x = 0.8 * *x + 0.2 * y;
                }
                normalize(current);
            }
            return u8::try_from(best.0 + 1).ok();
        }
        if best.1 >= DISTINCT || self.centers.len() >= MAX_LABELS || voiced_ms < 1_200 {
            return None;
        }
        self.centers.push(std::mem::take(&mut *unit));
        u8::try_from(self.centers.len()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_reset_reject_ties_and_never_invent_a_speaker_for_a_short_sound() {
        let mut speakers = Speakers::default();
        let mut a = [0.; DIMENSIONS];
        let mut b = a;
        a[0] = 1.;
        b[1] = 1.;
        assert_eq!(speakers.label(&a, 790, true), None);
        assert_eq!(speakers.label(&a, 1_500, false), None);
        assert_eq!(speakers.label(&[f32::NAN; DIMENSIONS], 1_500, true), None);
        assert_eq!(speakers.label(&[0.; DIMENSIONS], 1_500, true), None);
        assert_eq!(speakers.label(&a, 1_500, true), Some(1));
        assert_eq!(speakers.label(&b, 1_500, true), Some(2));
        assert_eq!(speakers.label(&a, 900, true), Some(1));
        assert_eq!(speakers.label(&b, 1_600, true), Some(2));
        let mut mix = a;
        mix[1] = 1.;
        assert_eq!(speakers.label(&mix, 1_600, true), None);
        mix[0] = 0.55;
        mix[1] = 0.;
        mix[2] = 0.83;
        assert_eq!(speakers.label(&mix, 1_600, true), None);
        assert_eq!(speakers.centers.len(), 2);
        assert_eq!(Speakers::default().label(&b, 1_500, true), Some(1));
        for i in 2..MAX_LABELS + 1 {
            let mut next = [0.; DIMENSIONS];
            next[i] = 1.;
            assert_eq!(
                speakers.label(&next, 2_000, true),
                (i < MAX_LABELS).then_some(i as u8 + 1)
            );
        }
    }
}
