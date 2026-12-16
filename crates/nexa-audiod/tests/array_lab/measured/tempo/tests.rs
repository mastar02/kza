use super::*;
use crate::measured::Timeline;

struct Voice;

impl VadEngine for Voice {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        Ok(frame[0].abs())
    }
}

struct Pulse(usize, usize, f32);
impl WakeEngine for Pulse {
    fn reset(&mut self) {
        self.0 = 0;
    }
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let n = self.0;
        self.0 += 1;
        Ok(if n == self.1 { self.2 } else { 0. })
    }
}

pub(super) fn fixture() -> (Input, Motion) {
    let pcm: Vec<f32> = (0..12 * FRAME_SAMPLES)
        .map(|n| (n % 137) as f32 / 200.)
        .collect();
    let mut session = Session::new(
        Voice,
        [Pulse(0, 4, 0.41), Pulse(0, 10, 0.71), Pulse(0, 5, 0.95)],
    );
    let motion = session.measure(&pcm);
    assert_eq!(motion, session.measure(&pcm), "state leaked across inputs");
    let input = Input {
        pcm: pcm.into(),
        feed: None,
        voiced: vec![true; 12],
        trigger: 1,
        score: 0.99,
    };
    (input, motion)
}

fn play(mut input: Input, motion: Motion) {
    motion.validate();
    motion.bind(&mut input);
    let line = Timeline::new(input.feed.unwrap());
    let audit = Audit::default();
    let mut model = motion.playback(
        TimedWake {
            feed: Some(line.clone()),
            index: 0,
            trigger: input.trigger,
            score: input.score,
        },
        audit.clone(),
    );
    model.reset();
    for (n, frame) in input.pcm.as_chunks::<FRAME_SAMPLES>().0.iter().enumerate() {
        assert_eq!(line.vad(n, frame, 1.), frame[0]);
        let primary = model.wake_score(frame).unwrap();
        assert_eq!(primary, if n == 4 { 0.41 } else { 0. });
        let extra = match n {
            4 => 0.95,
            9 => 0.71,
            _ => 0.,
        };
        assert_eq!(model.additional_score(), Some(extra));
    }
    line.finish();
    audit.verify(&motion);
}

#[test]
fn double_calls_keep_exact_inputs_and_primary_even_on_a_higher_tempo_hit() {
    let (input, motion) = fixture();
    assert_eq!(motion.tempo11.scores.len(), 13);
    assert_eq!(motion.tempo12.scores.len(), 14);
    assert_ne!(motion.tempo11.frames_sha256, motion.tempo12.frames_sha256);
    let encoded = serde_json::to_vec(&motion).unwrap();
    play(input, serde_json::from_slice(&encoded).unwrap());
}

#[test]
#[should_panic(expected = "changed model input")]
fn untouched_scores_cannot_hide_exchanged_model_inputs() {
    let (input, mut motion) = fixture();
    std::mem::swap(
        &mut motion.tempo11.frames_sha256,
        &mut motion.tempo12.frames_sha256,
    );
    play(input, motion);
}

#[test]
#[should_panic(expected = "tempo clock mismatch")]
fn promoting_the_tempo_peak_one_frame_early_is_rejected() {
    let (_, mut motion) = fixture();
    motion.extra.swap(3, 4);
    motion.validate();
}

#[test]
#[should_panic(expected = "invalid score")]
fn a_non_finite_losing_view_is_rejected() {
    let (_, mut motion) = fixture();
    motion.tempo11.scores[4] = f32::NAN.to_bits();
    motion.validate();
}

#[test]
#[should_panic(expected = "missing model call")]
fn a_trailing_low_score_must_be_present() {
    let (_, mut motion) = fixture();
    motion.tempo12.scores.pop();
    motion.validate();
}

#[test]
#[should_panic(expected = "wrong mixture")]
fn a_one_bit_wave_change_cannot_reuse_the_original_motion() {
    let (mut input, motion) = fixture();
    Arc::make_mut(&mut input.pcm)[0] = -0.;
    motion.bind(&mut input);
}
