//! WE5. Change five arrivals in a disposable copy of the tempo views only.
//! No room, service, capture endpoint, speech recognizer or permission path.
use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use nexa_audiod::hw::onnx::{OpenWakeWord, Silero, init_cpu};
use nexa_audiod::traits::{AudioError, VadEngine, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use serde_json::{Value, json};
use std::path::Path;

#[path = "wake_postfix/bank.rs"]
mod bank;
#[path = "wake_postfix/tests.rs"]
mod tests;

const BACKGROUND: usize = 5;
const PREFIX: usize = 10;
const SECONDARY: f32 = 0.55;

type Frame = [f32; FRAME_SAMPLES];

// The two replicas use the production resampler with the same initial phase.
// Their unused primary slot has neither weights nor a decision.
struct Slot(Option<OpenWakeWord>);

impl WakeEngine for Slot {
    fn reset(&mut self) {
        if let Some(model) = &mut self.0 {
            model.reset();
        }
    }

    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        match &mut self.0 {
            Some(model) => model.wake_score(frame),
            None => Ok(0.),
        }
    }
}

struct Engines<W, V> {
    reference: W,
    control: W,
    copy: W,
    vad: V,
}

fn engines(models: &Path) -> Engines<WakeBank<Slot>, Silero> {
    let open = || OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap();
    let views = || Some([Slot(Some(open())), Slot(Some(open()))]);
    Engines {
        reference: WakeBank::new(Slot(Some(open())), views()),
        control: WakeBank::new(Slot(None), views()),
        copy: WakeBank::new(Slot(None), views()),
        vad: Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
    }
}

fn scores(engine: &mut impl WakeEngine, samples: &Frame) -> (f32, f32) {
    let primary = engine.wake_score(samples).unwrap();
    // WakeBank normally retires a failed optional model. Here a missing
    // bank invalidates the entire experiment, even on an ineligible wave.
    let bank = engine.additional_score().unwrap();
    assert!([primary, bank].iter().all(|s| (0.0..=1.0).contains(s)));
    (primary, bank)
}

#[derive(Default)]
struct Scan {
    anchor: Option<usize>,
    eligible: bool,
    // Raw f32 bits: primary, bank, VAD, RMS, untouched control, contrast.
    trace: Vec<[u32; 6]>,
}

impl Scan {
    fn observe(&mut self, vad: f32, rms: f32) {
        assert!([vad, rms].iter().all(|s| (0.0..=1.0).contains(s)));
        if self.anchor.is_none() && vad >= 0.35 && rms >= 0.002 {
            let a = self.trace.len();
            self.anchor = Some(a);
            self.eligible = a >= BACKGROUND
                && self.trace[a - BACKGROUND..]
                    .iter()
                    .all(|row| f32::from_bits(row[2]) < 0.20);
        }
    }

    // Labels are only consulted here, after the last inference.
    fn row(self, case: &bank::Case, pcm: String) -> Value {
        let first_at = |column: usize| {
            self.trace.iter().position(|row| {
                f32::from_bits(row[0]) >= 0.40 || f32::from_bits(row[column]) >= SECONDARY
            })
        };
        let first = first_at(1);
        let post = first_at(5);
        let exposed = !case.request
            && self.trace.iter().any(|row| {
                f32::from_bits(row[5]) >= SECONDARY && f32::from_bits(row[1]) < SECONDARY
            });
        json!({
            "id": case.id, "sha256": case.sha256, "pcm": pcm, "frames": self.trace.len(),
            "anchor": self.anchor, "eligible": self.eligible, "trace": self.trace,
            "first": first, "post_first": post,
            "combined_first": first.into_iter().chain(post).min(),
            "new": first.is_none() && post.is_some(),
            "lost": first.is_some() && post.is_none(),
            "earlier": first.zip(post).is_some_and(|(x,y)| y < x),
            "exposed": exposed,
        })
    }
}

impl<W: WakeEngine, V: VadEngine> Engines<W, V> {
    fn scan(&mut self, frames: &[Frame]) -> Scan {
        self.reference.reset();
        self.control.reset();
        self.copy.reset();
        self.vad.reset();
        let mut scan = Scan::default();
        for (i, frame) in frames.iter().enumerate() {
            let vad = self.vad.speech_probability(frame).unwrap();
            let rms = frame_rms(frame);
            scan.observe(vad, rms);
            let (primary, bank) = scores(&mut self.reference, frame);
            let (_, control) = scores(&mut self.control, frame);
            assert_eq!(bank.to_bits(), control.to_bits(), "WE5 control drift");

            let start = scan.anchor.filter(|_| scan.eligible).map(|a| a + PREFIX);
            let post = match start {
                // After the test interval use the untouched observation.
                // Never feed the altered history back into either other bank.
                Some(s) if i >= s + BACKGROUND => bank,
                Some(s) if i >= s => {
                    let previous = i - PREFIX - BACKGROUND;
                    scores(&mut self.copy, &frames[previous]).1
                }
                _ => {
                    let (_, duplicate) = scores(&mut self.copy, frame);
                    assert_eq!(bank.to_bits(), duplicate.to_bits(), "WE5 prefix drift");
                    bank
                }
            };
            scan.trace
                .push([primary, bank, vad, rms, control, post].map(f32::to_bits));
        }
        scan
    }
}

#[test]
#[ignore = "WE5: pinned BA15 and local CPU ONNX only"]
fn synthetic_wake_postfix() {
    bank::run();
}
