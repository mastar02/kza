//! WA575. Two equal-rate clocks. No fill, lookahead, last-frame padding or
//! action. Both indices start at 0. Output j arrives on input floor((8*j+7)/9).
use super::{Case, Context, FRAME, SHA256, Serialize, WakeEngine, Write, expand, hex};

const LENGTH: usize = 1440;
const _: () = assert!(FRAME * 9 == LENGTH * 8);

#[derive(Serialize)]
struct Row<'a> {
    id: &'a str,
    sha256: &'a str,
    samples: usize,
    outputs: usize,
    discarded: usize,
    linear40: Vec<usize>,
    linear60: Vec<usize>,
    expanded40: Vec<usize>,
    expanded60: Vec<usize>,
    pcm_sha256: String,
    trace_sha256: String,
}

fn s16(x: f32) -> i16 {
    let raw = x * 32768.;
    let sample = raw as i16;
    assert_eq!(f32::from(sample), raw);
    sample
}

// Both models consume frame-aligned blocks. At most 1,120 remaining
// samples are held after one source frame. Never move a partial frame
// from one utterance to the next.
struct Stream {
    input: [[f32; FRAME]; 2],
    used: usize,
    pcm: Context,
    scores: Context,
}

impl Stream {
    fn push(&mut self, frame: &[f32; FRAME], models: &mut [impl WakeEngine; 2], row: &mut Row<'_>) {
        let src = frame.map(s16);
        let pair = [expand::linear(&src), expand::expand(&src)];
        // Hash both full S16 views per source frame, linear first, even
        // when the final samples will never reach the model.
        let mut buf = [0u8; 2 * LENGTH];
        for block in &pair {
            for (bytes, v) in buf.as_chunks_mut::<2>().0.iter_mut().zip(block) {
                *bytes = v.to_le_bytes();
            }
            self.pcm.update(&buf);
        }
        for j in 0..LENGTH {
            for (samples, source) in self.input.iter_mut().zip(&pair) {
                samples[self.used] = f32::from(source[j]) / 32768.;
            }
            self.used += 1;
            if self.used == FRAME {
                let i = row.outputs;
                let [a, b] = models;
                let linear = a.wake_score(&self.input[0]).unwrap();
                let expanded = b.wake_score(&self.input[1]).unwrap();
                for score in [linear, expanded] {
                    assert!((0.0..=1.0).contains(&score), "invalid probability");
                    self.scores.update(&score.to_le_bytes());
                }
                if linear >= 0.40 {
                    row.linear40.push(i);
                }
                if linear >= 0.60 {
                    row.linear60.push(i);
                }
                if expanded >= 0.40 {
                    row.expanded40.push(i);
                }
                if expanded >= 0.60 {
                    row.expanded60.push(i);
                }
                self.used = 0;
                row.outputs += 1;
            }
        }
    }
}

pub(super) fn write_row(
    case: &Case,
    pcm: &[f32],
    models: &mut [impl WakeEngine; 2],
    out: &mut dyn Write,
) {
    let (frames, tail) = pcm.as_chunks::<FRAME>();
    assert!(!frames.is_empty() && tail.is_empty() && pcm.len() == case.samples);
    for model in models.iter_mut() {
        model.reset();
    }
    let mut stream = Stream {
        input: [[0.; FRAME]; 2],
        used: 0,
        pcm: Context::new(&SHA256),
        scores: Context::new(&SHA256),
    };
    let mut row = Row {
        id: &case.id,
        sha256: &case.sha256,
        samples: case.samples,
        outputs: 0,
        discarded: 0,
        linear40: vec![],
        linear60: vec![],
        expanded40: vec![],
        expanded60: vec![],
        pcm_sha256: String::new(),
        trace_sha256: String::new(),
    };
    for (i, f) in frames.iter().enumerate() {
        stream.push(f, models, &mut row);
        assert_eq!(row.outputs, (i + 1) * 9 / 8);
        assert_eq!(stream.used, (i + 1) * LENGTH % FRAME);
    }
    row.discarded = stream.used;
    row.pcm_sha256 = hex(stream.pcm.finish().as_ref());
    row.trace_sha256 = hex(stream.scores.finish().as_ref());
    serde_json::to_writer(out, &row).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;
    use ring::digest::digest;
    use serde_json::{Value, json};
    use std::panic::catch_unwind;

    #[derive(Default)]
    struct Probe {
        votes: Vec<f32>,
        received: Vec<f32>,
        resets: usize,
        fail: Option<usize>,
    }

    impl WakeEngine for Probe {
        fn reset(&mut self) {
            self.received.clear();
            self.resets += 1;
        }
        fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
            if self.fail == Some(self.received.len() / FRAME) {
                return Err(AudioError::Unavailable);
            }
            assert_eq!(frame.len(), FRAME);
            let i = self.received.len() / FRAME;
            self.received.extend_from_slice(frame);
            Ok(self.votes.get(i).copied().unwrap_or(0.))
        }
    }
    fn run(pcm: &[f32], models: &mut [Probe; 2]) -> Value {
        let case = Case {
            id: "synthetic".into(),
            sha256: "test".into(),
            samples: pcm.len(),
        };
        let mut out = vec![];
        write_row(&case, pcm, models, &mut out);
        serde_json::from_slice(&out).unwrap()
    }
    #[test]
    fn source_prefix_has_a_unique_delivery_clock() {
        let mut models = <[Probe; 2]>::default();
        let mut input = vec![];
        let mut expected = [vec![], vec![]];
        let mut raw = vec![];
        for i in 0..17 {
            let source: [i16; FRAME] = std::array::from_fn(|j| (j * 137 + i * 5381) as i16);
            input.extend(source.map(|x| f32::from(x) / 32768.));
            for (dest, block) in expected
                .iter_mut()
                .zip([expand::linear(&source), expand::expand(&source)])
            {
                raw.extend(block.iter().flat_map(|s| s.to_le_bytes()));
                dest.extend(block.map(|x| f32::from(x) / 32768.));
            }
            let row = run(&input, &mut models);
            let count = (i + 1) * 9 / 8;
            assert_eq!(row["outputs"], count);
            assert_eq!(row["discarded"], (i + 1) * LENGTH - count * FRAME);
            assert_eq!(row["pcm_sha256"], hex(digest(&SHA256, &raw).as_ref()));
            for (model, stream) in models.iter().zip(&expected) {
                assert_eq!(model.resets, i + 1);
                assert_eq!(model.received, stream[..count * FRAME]);
            }
        }
        let row = run(&[0.; FRAME], &mut models);
        assert_eq!(row["discarded"], 160);
        assert!(models.iter().all(|p| p.received == [0.; FRAME]));
    }

    #[test]
    fn scores_keep_each_crossing_in_output_order_including_a_double_release() {
        let mut models = <[Probe; 2]>::default();
        models[0].votes = vec![0.40, 0.399, 0.60, 0.59, 0., 0., 0., 0.95, 0.40];
        models[1].votes = vec![0., 0., 0.45, 0.61, 0., 0., 0., 0.60, 1.];
        let row = run(&[0.; 8 * FRAME], &mut models);
        assert_eq!(row["linear40"], json!([0, 2, 3, 7, 8]));
        assert_eq!(row["linear60"], json!([2, 7]));
        assert_eq!(row["expanded40"], json!([2, 3, 7, 8]));
        assert_eq!(row["expanded60"], json!([3, 7, 8]));
        let all: Vec<u8> = (0..9)
            .flat_map(|i| models.iter().flat_map(move |m| m.votes[i].to_le_bytes()))
            .collect();
        assert_eq!(row["trace_sha256"], hex(digest(&SHA256, &all).as_ref()));
    }

    #[test]
    fn both_models_must_return_valid_results_on_every_consumed_frame() {
        for side in 0..2 {
            for value in [
                None,
                Some(f32::NAN),
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
                Some(-0.001),
                Some(1.001),
            ] {
                assert!(
                    catch_unwind(|| {
                        let mut models = <[Probe; 2]>::default();
                        models[side].fail = value.is_none().then_some(1);
                        models[side].votes = vec![0., value.unwrap_or(0.)];
                        run(&[0.; 2 * FRAME], &mut models)
                    })
                    .is_err()
                );
            }
            for output in [0, 7, 8] {
                let mut out = Vec::new();
                let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut models = <[Probe; 2]>::default();
                    models[side].fail = Some(output);
                    let case = Case {
                        id: "synthetic".into(),
                        sha256: "test".into(),
                        samples: 8 * FRAME,
                    };
                    write_row(&case, &[0.; 8 * FRAME], &mut models, &mut out);
                }));
                assert!(result.is_err() && out.is_empty());
            }
        }
        for pcm in [
            &[][..],
            &[0.; FRAME - 1],
            &[0.; FRAME + 1],
            &[-1.0001; FRAME],
            &[1.; FRAME],
            &[f32::NAN; FRAME],
            &[0.001; FRAME],
        ] {
            assert!(catch_unwind(|| run(pcm, &mut <[Probe; 2]>::default())).is_err());
        }
    }

    #[test]
    fn complete_input_must_match_the_announced_length() {
        let wrong = Case {
            id: "synthetic".into(),
            sha256: "test".into(),
            samples: 2 * FRAME,
        };
        assert!(
            catch_unwind(|| write_row(
                &wrong,
                &[0.; FRAME],
                &mut <[Probe; 2]>::default(),
                &mut Vec::new()
            ))
            .is_err()
        );
    }

    #[test]
    fn the_digest_witnesses_bits_even_when_the_decisions_agree() {
        let mut models = <[Probe; 2]>::default();
        let mut positive = run(&[0.; FRAME], &mut models);
        models[1].votes = vec![-0.0];
        let mut negative = run(&[0.; FRAME], &mut models);
        assert_ne!(
            positive.as_object_mut().unwrap().remove("trace_sha256"),
            negative.as_object_mut().unwrap().remove("trace_sha256")
        );
        assert_eq!(positive, negative);
    }
}
