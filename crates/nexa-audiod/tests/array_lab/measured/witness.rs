//! Read-only observer for the synthetic array. Never passes a signal to the arbiter.
use nexa_audiod::dsp::{FRAME_SAMPLES, NoiseFloorTracker, frame_rms};
use serde_json::{Value, json};

use super::{Feed, Input};
use crate::ROOMS;

pub(crate) struct Streams([Feed; 4]);

impl Streams {
    pub(crate) fn optional(inputs: &[Input; 4], rotation: usize) -> Option<Self> {
        if std::env::var_os("NEXA_ARRAY_WITNESS")? != "sustained-v1" {
            panic!("unsupported synthetic witness protocol");
        }
        assert!(rotation < 4);
        Some(Self(std::array::from_fn(|room| {
            let feed = inputs[(room + 4 - rotation) % 4].feed.as_ref().unwrap();
            assert!(!feed.trace.probe.is_empty());
            feed.clone()
        })))
    }

    pub(crate) fn observe(&self, winner: &str, clip: &[u8]) -> Value {
        let here = ROOMS.iter().position(|room| *room == winner).unwrap();
        let (start, limit) = bounds(&self.0[here].pcm, clip).unwrap();
        let evidence = self
            .0
            .each_ref()
            .map(|feed| levels(&feed.pcm, &feed.trace.vad, start, limit));
        let own = peak(evidence[here].as_deref().unwrap(), None);
        let rooms = self.0.each_ref().map(|f| f.trace.vad.len() >= limit);
        let peaks: [Option<(usize, u32)>; 4] = std::array::from_fn(|i| {
            let own = own?;
            let (offset, score) = if i == here {
                own
            } else {
                peak(evidence[i].as_deref()?, Some(own.0))?
            };
            Some((offset + start, score.to_bits()))
        });
        json!({"start":start,"limit":limit,"present":rooms,"peaks":peaks})
    }
}

// Align using only bits. The index search is an offline identity check,
// never a source of evidence about later samples. Last block, even a
// partial one, is not necessarily delivered yet on another channel.
fn bounds(pcm: &[f32], clip: &[u8]) -> Option<(usize, usize)> {
    if clip.is_empty() || !clip.len().is_multiple_of(4) {
        return None;
    }
    let samples = clip.len() / 4;
    let mut matches = (0..=pcm.len().checked_sub(samples)?)
        .step_by(FRAME_SAMPLES)
        .filter(|&at| {
            pcm[at..at + samples]
                .iter()
                .zip(clip.as_chunks::<4>().0)
                .all(|(value, bytes)| value.to_le_bytes() == *bytes)
        });
    let start = matches.next()? / FRAME_SAMPLES;
    matches
        .next()
        .is_none()
        .then_some((start, start + (samples - 1) / FRAME_SAMPLES))
}

fn levels(pcm: &[f32], vad: &[f32], start: usize, limit: usize) -> Option<Vec<f32>> {
    assert!(start <= limit);
    assert_eq!(vad.len() * FRAME_SAMPLES, pcm.len());
    if limit > vad.len() {
        return None;
    }
    let mut floor = NoiseFloorTracker::default();
    let mut values = Vec::with_capacity(limit - start);
    for (i, (&speech, frame)) in vad[..limit]
        .iter()
        .zip(pcm.as_chunks::<FRAME_SAMPLES>().0)
        .enumerate()
    {
        let rms = frame_rms(frame);
        assert!(rms.is_finite() && (0.0..=1.0).contains(&speech));
        if i >= start {
            let threshold = 1.8 * floor.floor();
            values.push(if speech >= 0.5 && rms >= threshold {
                rms / threshold
            } else {
                0.
            });
        }
        if speech < 0.2 && rms > 0. {
            floor.observe(rms);
        }
    }
    Some(values)
}

fn peak(values: &[f32], anchor: Option<usize>) -> Option<(usize, f32)> {
    let mut best = None;
    let mut highest = 0.;
    for (i, triple) in values.windows(3).enumerate() {
        if anchor.is_some_and(|offset| i.abs_diff(offset) > 2) {
            continue;
        }
        let score = triple[0].min(triple[1]).min(triple[2]);
        if score > highest {
            best = Some((i, score));
            highest = score;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frames(blocks: &[f32]) -> Vec<f32> {
        blocks
            .iter()
            .flat_map(|x| std::iter::repeat_n(*x, FRAME_SAMPLES))
            .collect()
    }
    fn bytes(pcm: &[f32]) -> Vec<u8> {
        pcm.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn location_is_unique_aligned_bit_exact_and_excludes_the_last_block() {
        let input = frames(&[-0., 0., 1., 0., -1., 1.]);
        assert_eq!(bounds(&input, &bytes(&frames(&[-0.]))), Some((0, 0)));
        assert_eq!(bounds(&input, &bytes(&frames(&[0.]))), None);
        let clip = bytes(&input[FRAME_SAMPLES..4 * FRAME_SAMPLES]);
        assert_eq!(bounds(&input, &clip), Some((1, 3)));
        assert_eq!(bounds(&input, &clip[..clip.len() - 12]), Some((1, 3)));
        assert_eq!(bounds(&input, &clip[4..]), None);
        assert_eq!(bounds(&input, &clip[..clip.len() - 1]), None);
        assert_eq!(bounds(&input, &[]), None);
        assert_eq!(bounds(&input, &bytes(&frames(&[0.25]))), None);
    }

    #[test]
    fn exclude_future_impulses_and_absent_channels() {
        let pcm = frames(&[0.1, 0.1, 0.1, 0.1, 0.4, 0.4, 0.4]);
        let vad = [0.8, 0.49, 0.5, 0.8, 0.9, 0.9, 0.9];
        let before = levels(&pcm, &vad, 0, 4).unwrap();
        assert!(peak(&before, None).is_none());
        let after = levels(&pcm, &vad, 0, 5).unwrap();
        assert_eq!(peak(&after, None).unwrap().0, 2);
        assert!(levels(&pcm, &vad, 2, 8).is_none());
        let mut corrupt = pcm.clone();
        corrupt[4 * FRAME_SAMPLES] = f32::NAN;
        assert_eq!(levels(&corrupt, &vad, 0, 4).unwrap(), before);
    }

    #[test]
    fn floor_uses_earlier_quiet_evidence_only_and_is_gain_relative() {
        let mut vad = vec![0.; 13];
        vad.extend([0.5; 3]);
        let read = |gain: f32| {
            let mut pcm = vec![0.008 * gain; 13];
            pcm.extend([0.04 * gain; 3]);
            levels(&frames(&pcm), &vad, 13, 16).unwrap()
        };
        assert_eq!(read(1.), read(2.));
        assert!((read(1.)[0] - 5. / 1.8).abs() < 0.001);
        let mut zeros = frames(&[0.; 13]);
        zeros.extend(frames(&[0.002; 3]));
        assert_eq!(peak(&levels(&zeros, &vad, 13, 16).unwrap(), None), None);
    }

    #[test]
    fn first_sustained_maximum_not_spikes_and_only_synchronous_competition() {
        let v = [1., 2., 4., 2., 2., 0., 18., 18., 18.];
        assert_eq!(peak(&v, None), Some((6, 18.)));
        assert_eq!(peak(&v, Some(3)), Some((1, 2.)));
        assert_eq!(peak(&v, Some(4)), Some((6, 18.)));
        assert_eq!(peak(&v, Some(10)), None);
        assert_eq!(peak(&[0., 8., 9., 0.], None), None);
    }
}
