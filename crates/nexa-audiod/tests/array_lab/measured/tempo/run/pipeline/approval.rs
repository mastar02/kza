//! A deterministic acceptor, not an ASR or an authorization decision.
//! A tie can have four identical mixtures. Preserve all matching origins.
use super::*;
use nexa_proto::v1::AudioUtterance;

const ANSWER: &str = "approved";

fn locate(source: &[f32], clip: &[f32]) -> Option<usize> {
    assert!(!clip.is_empty());
    let mut starts = (0..=source.len().checked_sub(clip.len())?)
        .step_by(FRAME_SAMPLES)
        .filter(|&start| {
            source[start..start + clip.len()]
                .iter()
                .zip(clip)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
    let first = starts.next()?;
    assert_eq!(starts.next(), None, "ambiguous interval within a room");
    Some(first)
}

#[derive(Serialize)]
pub(super) struct Call {
    pcm: String,
    samples: usize,
    starts: [Option<usize>; 4],
}

pub(super) type Calls = Arc<Mutex<Vec<Call>>>;

pub(super) struct Approve {
    pub calls: Calls,
    pub inputs: Arc<[Input; 4]>,
}

impl ShadowStt for Approve {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        // Hold this guard across validation so worker failure cannot look like
        // an ordinary empty answer or produce a successful evidence file.
        let mut calls = self.calls.lock().unwrap();
        const PAD: usize = 4 * FRAME_SAMPLES;
        assert!(samples.len() > 2 * PAD);
        let end = samples.len() - PAD;
        assert!(
            samples[..PAD]
                .iter()
                .chain(&samples[end..])
                .all(|s| s.to_bits() == 0)
        );
        let clip = &samples[PAD..end];
        let starts = self.inputs.each_ref().map(|input| locate(&input.pcm, clip));
        assert!(starts.iter().any(Option::is_some));
        let bytes: Vec<_> = clip.iter().flat_map(|s| s.to_le_bytes()).collect();
        calls.push(Call {
            pcm: fingerprint(&bytes),
            samples: clip.len(),
            starts,
        });
        Ok(ANSWER.into())
    }
}

pub(super) fn published(
    inputs: &[Input; 4],
    calls: &[Call],
    rooms: &[Value; 4],
    received: &[AudioUtterance],
) -> Vec<Value> {
    let mut available: Vec<_> = calls.iter().collect();
    let mut counts = [0_u64; 4];
    let mut rows = Vec::new();
    for u in received {
        let room = slot(&u.room_id);
        counts[room] += 1;
        assert_eq!(u.sample_rate, 16_000);
        assert!(u.follow_up_of.is_empty());
        let (chunks, tail) = u.pcm_f32le.as_chunks::<4>();
        assert!(tail.is_empty());
        let clip: Vec<_> = chunks.iter().copied().map(f32::from_le_bytes).collect();
        let start = locate(&inputs[room].pcm, &clip).unwrap();
        let end = start + clip.len();
        let pcm = fingerprint(&u.pcm_f32le);
        let kind = match u.kind() {
            UtteranceKind::Command => "primary",
            UtteranceKind::RecoveredCommand => "recovered",
            UtteranceKind::MultiRateWake => "tempo",
            _ => panic!("unexpected publication"),
        };
        if kind == "tempo" {
            assert_eq!(u.parakeet_shadow_text, ANSWER);
            let i = available
                .iter()
                .position(|c| {
                    c.pcm == pcm && c.samples == clip.len() && c.starts[room] == Some(start)
                })
                .unwrap();
            available.remove(i);
        } else {
            assert!(u.parakeet_shadow_text.is_empty());
            assert_eq!(u.parakeet_latency_ms, 0);
        }
        let score = probability(u.wake_score);
        assert!(rooms[room]["opens"].as_array().unwrap().iter().any(|o| {
            let sample = o["frame"].as_u64().unwrap() as usize * FRAME_SAMPLES;
            o["tempo"] == (kind == "tempo") && o["score"] == score && (start..end).contains(&sample)
        }));
        rows.push(json!({"room":room,"kind":kind,"score":score,"solo":u.uncontested_wake,
            "ambiguous":u.ambiguous_source,"cut":u.leading_speech_cut,"start":start,"end":end,"pcm":pcm}));
    }
    for (status, count) in rooms.iter().zip(counts) {
        assert_eq!(status["published"], count);
    }
    rows
}

#[test]
fn matching_checks_the_last_half_frame_and_the_sign_of_zero() {
    let mut samples: Vec<f32> = (0..3 * FRAME_SAMPLES).map(|i| i as f32).collect();
    samples[2 * FRAME_SAMPLES] = -0.;
    let mut clip = samples[FRAME_SAMPLES..5 * FRAME_SAMPLES / 2].to_vec();
    assert_eq!(locate(&samples, &clip), Some(FRAME_SAMPLES));
    clip[FRAME_SAMPLES] = 0.;
    assert_eq!(locate(&samples, &clip), None);
}
